#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun bounty).

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Python 3.13 standard library only.

Method (robust, medians plus one L2 split search, no fitted models):
  1. Separate low inactive "floor" readings from active readings with the
     largest multiplicative gap in the sorted values, validated so a genuine
     step plateau or a spike baseline is never mistaken for floor.
  2. Apply the insufficient_data rules A (<15 active readings) and B
     (active span < 14 days) on active readings, glitches included.
  3. Drop isolated sensor glitches (a reading far from the medians on both
     sides while those sides agree with each other); skipped above 5,000
     readings, where the medians below are already glitch-proof.
  4. Track the level with an asymmetric [T-7d, T+2d] median, which averages
     daily/weekly cycles with little lag, and detect the first sustained
     departure from the baseline, refining the baseline locally (bimodal
     lower cluster when the window straddles a step) so slow drift cannot
     fake an early onset; restart transients are rejected because the
     level does not stay up over the next 7 days.
  5. Classify a confirmed change by its shape: spike_recovery (rises then
     returns most of the way), step_stable (abrupt, then flat, with the
     onset walked back to the short-median crossing) or sustained_rise
     (keeps climbing / slow transition, with the onset refined by
     extrapolating the post-onset level slope back to the baseline).
  6. Apply rule C: a departure only at the very end with 2-5 elevated
     readings and under 7 days of tail is insufficient_data (a decaying
     restart transient or a return to an earlier high regime is not a
     departure at all).
"""
import json
import math
import os
import sys
from bisect import bisect_left, bisect_right

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")

# --- tunables (log-space; a ratio r is log(r)) ---
FLOOR_GAP = 1.5        # min multiplicative gap to split floor from active
FLOOR_ABS_MAX = 0.25   # low cluster max at or below this is floor-like
CHANGE_LOG = 0.15      # level rise (log) that counts as a departure
CONFIRM_LOG = 0.12     # level rise that must persist after a departure
END_RETURN_LOG = 0.40  # end level within this of baseline counts as returned
PEAK_DROP_LOG = 0.30   # peak-to-end log drop that marks a spike
TRANSITION_DAYS = 7.0  # transition longer than this is a rise, not a step
HALF_WINDOW = 5.0      # centred level window, days either side


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return xs[m]
    return 0.5 * (xs[m - 1] + xs[m])


def split_floor(t, v):
    """Return (active_mask) separating low inactive floor readings.

    Tries the sorted-value gaps from largest ratio down; the first gap whose
    low side looks like a floor wins: tiny absolute values that are also a
    small fraction of the high level, or a low side spread across the time
    range (interleaved floor readings). Falls back to 'all active'.
    """
    n = len(v)
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    gaps = []
    for i in range(n - 1):
        lo, hi = sv[i], sv[i + 1]
        if lo > 0 and hi > lo:
            gaps.append((hi / lo, i))
    gaps.sort(reverse=True)
    t0, t1 = t[0], t[-1]
    span = max(t1 - t0, 1e-9)
    for ratio, i in gaps:
        if ratio < FLOOR_GAP:
            break
        nlow = i + 1
        nhigh = n - nlow
        if nlow < 2 or nhigh < 5:
            continue
        low_vals = sv[:nlow]
        high_vals = sv[nlow:]
        low_times = [t[j] for j in order[:nlow]]
        high_times = [t[j] for j in order[nlow:]]
        low_max = low_vals[-1]
        low_med = median(low_vals)
        high_med = median(high_vals)
        low_span = (max(low_times) - min(low_times)) / span
        high_span = (max(high_times) - min(high_times)) / span
        floor_like = (low_max <= FLOOR_ABS_MAX
                      and (low_med <= 0.15 * high_med or low_span >= 0.6))
        spread = (low_span >= 0.6 and high_span >= 0.6
                  and nlow <= 0.6 * n)
        if floor_like or spread:
            thr = math.sqrt(sv[i] * sv[i + 1])
            return [x > thr for x in v]
    return [True] * n


def deglitch(t, y):
    """Drop isolated glitches: a point far (log) from the medians of both
    neighbouring windows while those windows agree with each other."""
    n = len(y)
    keep = [True] * n
    for i in range(n):
        prev = y[max(0, i - 4):i]
        nxt = y[i + 1:i + 5]
        if len(prev) < 2 or len(nxt) < 2:
            continue
        mp, mn = median(prev), median(nxt)
        if abs(mp - mn) < 0.10 and abs(y[i] - mp) > 0.7 and abs(y[i] - mn) > 0.7:
            keep[i] = False
    return keep


def _window_vals(T, Y, i, before, after, maxn=21):
    """Values of Y in [T[i]-before, T[i]+after], stride-subsampled to maxn.

    After a long inactive gap the window may hold too few readings for a
    stable median, so extend it backward until it holds at least 4."""
    lo = bisect_left(T, T[i] - before)
    hi = bisect_right(T, T[i] + after)
    while hi - lo < 4 and lo > 0:
        lo -= 1
    cnt = hi - lo
    if cnt <= maxn:
        return Y[lo:hi]
    step = cnt / maxn
    return [Y[lo + int(k * step)] for k in range(maxn)]


def level_curve(T, Y):
    """Level curve: median over [T-7d, T+2d]. Mostly backward-looking (so a
    step is not seen early) yet spanning 9 days (so daily/weekly cycles are
    averaged out)."""
    return [median(_window_vals(T, Y, i, 7.0, 2.0)) for i in range(len(T))]


def centred_level(T, Y):
    """Centred +-5 day median level curve (no lag; used only to refine the
    onset of a gradual rise, where looking ahead is harmless)."""
    return [median(_window_vals(T, Y, i, HALF_WINDOW, HALF_WINDOW))
            for i in range(len(T))]


def fwd_median(T, Y, i, days):
    """Median of Y over readings in [T[i], T[i]+days] (stride-capped)."""
    lo = i
    hi = bisect_right(T, T[i] + days)
    cnt = hi - lo
    if cnt <= 21:
        return median(Y[lo:hi])
    step = cnt / 21.0
    return median([Y[lo + int(k * step)] for k in range(21)])


def segment(y):
    """Recursive binary segmentation (L2 on log values, prefix sums).

    Returns a list of (start_index, end_index_exclusive, level) segments.
    """
    n = len(y)
    if n == 0:
        return []
    # Subsample long series: segment boundaries only need day-level
    # resolution, and the O(n log n) scan is the main cost at 30k points.
    stride = 1
    if n > 2000:
        stride = n // 2000
        y = y[::stride]
        n = len(y)
    # robust noise scale from residuals against a 5-point rolling median
    res = []
    for i in range(n):
        w = y[max(0, i - 2):min(n, i + 3)]
        res.append(y[i] - median(w))
    med = median(res)
    sigma = 1.4826 * median([abs(r - med) for r in res])
    if sigma < 0.02:
        sigma = 0.02
    penalty = 10.0 * sigma * sigma * math.log(max(n, 2))
    pref = [0.0] * (n + 1)
    pref2 = [0.0] * (n + 1)
    for i, v in enumerate(y):
        pref[i + 1] = pref[i] + v
        pref2[i + 1] = pref2[i] + v * v

    def sse(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = pref[b] - pref[a]
        s2 = pref2[b] - pref2[a]
        return s2 - s * s / m

    bounds = [0]

    def rec(a, b):
        if b - a < 8:
            return
        base = sse(a, b)
        best_k, best_gain = -1, 0.0
        for k in range(a + 4, b - 3):
            gain = base - sse(a, k) - sse(k, b)
            if gain > best_gain:
                best_gain, best_k = gain, k
        if best_k > 0 and best_gain > penalty:
            bounds.append(best_k)
            rec(a, best_k)
            rec(best_k, b)

    rec(0, n)
    bounds = sorted(set(bounds + [n]))
    segs = []
    for s in range(len(bounds) - 1):
        a, b = bounds[s], bounds[s + 1]
        segs.append((a, b, median(y[a:b])))
    # merge adjacent segments whose levels are close
    merged = [segs[0]]
    for a, b, lvl in segs[1:]:
        pa, pb, plvl = merged[-1]
        if abs(lvl - plvl) < 0.10:
            merged[-1] = (pa, b, median(y[pa:b]))
        else:
            merged.append((a, b, lvl))
    # scale boundaries back to the original index space
    return [(a * stride, b * stride, lvl) for a, b, lvl in merged]


def classify(t, v):
    n = len(t)
    active = split_floor(t, v)
    ta = [t[i] for i in range(n) if active[i]]
    va = [v[i] for i in range(n) if active[i]]
    # Rule A / B (glitches count as active readings).
    if len(ta) < 15 or (ta[-1] - ta[0]) < 14.0:
        return "insufficient_data", None
    y = [math.log(x) for x in va]
    if len(ta) > 5000:
        # at this density the level/short medians are already glitch-proof
        T, Y = ta, y
    else:
        keep = deglitch(ta, y)
        T = [ta[i] for i in range(len(ta)) if keep[i]]
        Y = [y[i] for i in range(len(y)) if keep[i]]
    if len(T) < 15 or (T[-1] - T[0]) < 14.0:
        return "insufficient_data", None
    m = len(T)
    level = level_curve(T, Y)

    def first_crossing(base):
        """First index i >= 6 whose centred level is clearly above base
        and stays above it (next-7 median and 7-day forward median)."""
        for i in range(6, m):
            if level[i] <= base + CHANGE_LOG:
                continue
            nxt = Y[i:min(m, i + 7)]
            if len(nxt) < 2 or median(nxt) <= base + CONFIRM_LOG:
                continue
            if m - i >= 3 and fwd_median(T, Y, i, 7.0) <= base + CONFIRM_LOG:
                continue
            return i
        return -1

    # Early baseline: median of the cycle-averaged level curve over
    # the first fifth of the time span. A fifth is short enough that even
    # an early onset contaminates under half of it, and the 9-day level
    # curve smooths the daily/weekly cycle, so a raw median cannot sit on
    # a cycle peak or in a trough.
    span0 = T[-1] - T[0]
    early = [Y[j] for j in range(m) if T[j] <= T[0] + 0.20 * span0]
    if len(early) >= 5:
        base = median(early)
    else:
        base = median(Y[:6])

    # Refine the departure against a LOCAL baseline: the level just before
    # the crossing, so slow drift and cycles cannot fake an early onset.
    onset_idx = first_crossing(base)
    for _ in range(3):
        if onset_idx < 0:
            break
        tc = T[onset_idx]
        # end 10 days before the crossing: the detected crossing can lag
        # the true onset by days, so the window must not include post-onset
        # readings, which would inflate the local baseline
        win = [Y[j] for j in range(m) if tc - 25.0 <= T[j] <= tc - 10.0]
        if len(win) < 4:
            win = Y[max(0, onset_idx - 12):max(1, onset_idx - 2)]
        if len(win) < 4:
            break
        # If the window straddles a step (the detected crossing
        # lagged), its values are bimodal: use the lower cluster, which
        # is the pre-onset baseline. A unimodal window keeps its median.
        sw = sorted(win)
        best_gap, best_k = 0.0, -1
        for k in range(len(sw) - 1):
            g = sw[k + 1] - sw[k]
            if g > best_gap:
                best_gap, best_k = g, k
        if best_gap > 0.15 and best_k + 1 >= 4 and len(sw) - best_k - 1 >= 2:
            local_base = median(sw[:best_k + 1])
        else:
            local_base = median(win)
        new_idx = first_crossing(local_base)
        if new_idx < 0:
            base = local_base
            break
        if new_idx == onset_idx:
            base = local_base
            break
        base = local_base
        onset_idx = new_idx

    if onset_idx < 0:
        return "no_change", None

    onset = T[onset_idx]
    post_n = m - onset_idx
    post_span = T[-1] - onset
    pre_idx = onset_idx - 1

    # Elevated tail readings after the departure.
    elev = [j for j in range(onset_idx, m) if Y[j] > base + CHANGE_LOG]
    strong = [j for j in range(onset_idx, m) if Y[j] > base + 0.25]
    if post_n < 7 or post_span < 14.0:
        # Unconfirmed departure. Rule C: a clear tail departure with 2-5
        # strongly elevated readings inside 7 days of the tail midpoint is
        # insufficient_data. A decaying restart transient or a return to an
        # earlier high regime is not a departure at all, so it stays
        # no_change; a weak end-of-series wobble (drift / cycles) is noise.
        if len(strong) >= 2:
            first_elev = T[strong[0]]
            last_pre = T[pre_idx] if pre_idx >= 0 else T[0]
            mid = 0.5 * (last_pre + first_elev)
            if T[-1] - mid < 7.0 and len(strong) <= 5:
                if Y[strong[-1]] < Y[strong[0]] - 0.10:
                    return "no_change", None
                tail_lvl = median([Y[j] for j in strong])
                for _, _, lvl in segment(Y):
                    if abs(tail_lvl - lvl) < 0.12 and lvl > base + CHANGE_LOG:
                        return "no_change", None
                return "insufficient_data", None
            return "insufficient_data", None
        return "no_change", None

    # Confirmed change: classify its shape.
    # Short median (+-2 days), only where the onset refinement looks:
    # the 12 days before the detected onset and a few readings after.
    lo_i = onset_idx
    while lo_i > 0 and T[lo_i - 1] >= T[onset_idx] - 12.0:
        lo_i -= 1
    hi_i = min(m, onset_idx + 5)
    short = [0.0] * m
    for i in range(lo_i, hi_i):
        short[i] = median(_window_vals(T, Y, i, 2.0, 2.0))
    span = T[-1] - T[0]
    tail_start = T[-1] - 0.15 * span
    end_vals = [Y[j] for j in range(m) if T[j] >= tail_start]
    if len(end_vals) < 5:
        end_vals = Y[-5:]
    end_level = median(end_vals)
    segs = segment(Y)
    post_levels = [lvl for a, b, lvl in segs if b > onset_idx]
    peak_level = max(post_levels + [max(level[onset_idx:])])
    # Transition duration, measured on a short centred median (5
    # readings) so the 9-day level curve's lag after a step cannot inflate
    # it: from first crossing of base+0.10 near the onset to first time the
    # short level reaches 90% of the way to the end level and stays there.
    # The window is split at any long inactive gap inside it, so pre-gap
    # readings cannot borrow post-gap values.
    def short_g(i):
        lo = max(0, i - 2)
        hi = min(m, i + 3)
        gi, gmax = -1, 0.0
        for k in range(lo + 1, hi):
            g = T[k] - T[k - 1]
            if g > gmax:
                gmax, gi = g, k
        if gmax > 4.0:
            vals = Y[lo:gi] if i < gi else Y[gi:hi]
        else:
            vals = Y[lo:hi]
        return median(vals) if vals else Y[i]
    # shortg is only read from onset_idx-2 onward (start_cross/t90)
    shortg = [0.0] * m
    for i in range(max(0, onset_idx - 2), m):
        shortg[i] = short_g(i)
    start_cross = -1
    for i in range(max(0, onset_idx - 2), m):
        if shortg[i] > base + 0.10:
            start_cross = i
            break
    if start_cross < 0:
        start_cross = onset_idx
    target = base + 0.9 * (end_level - base)
    t90 = -1
    for i in range(start_cross, m):
        if shortg[i] > target and median(shortg[i:min(m, i + 5)]) > target:
            t90 = i
            break
    trans_days = (T[t90] - T[start_cross]) if t90 >= 0 else float("inf")

    def refine_walkback(idx, thresh=0.08, floor=0.03):
        """Walk the onset back (at most 12 days) toward the start of the
        departure: earliest index whose short level is above base+thresh,
        stays above it for the next few readings, and never returns to
        baseline before the detected onset."""
        lo_t = T[idx] - 12.0
        first = idx
        while first > 6 and T[first - 1] >= lo_t:
            first -= 1
        for i in range(first, idx + 1):
            if short[i] > base + thresh:
                if median(short[i:min(m, i + 3)]) > base + thresh and all(
                        short[j] > base + floor for j in range(i, idx + 1)):
                    nxt = Y[i:min(m, i + 7)]
                    if len(nxt) >= 2 and median(nxt) > base + CONFIRM_LOG:
                        return i
        return idx

    def refine_rise(idx):
        """Gradual rise: fit a line through the level curve over the 10
        days after the detected onset and extrapolate it back to
        base+0.10, then subtract the level curve's ~2-day lag. Clamped
        into the 12-day walk-back window and never before the continuous
        elevated run, so a pre-onset drift cannot drag it far back."""
        j1 = idx
        while j1 < m and T[j1] <= T[idx] + 10.0:
            j1 += 1
        pts = [(T[j], level[j]) for j in range(idx, max(idx + 4, j1))]
        if len(pts) >= 4:
            nn = len(pts)
            mt = sum(p[0] for p in pts) / nn
            ml = sum(p[1] for p in pts) / nn
            var = sum((p[0] - mt) ** 2 for p in pts)
            if var > 0:
                slope = sum((p[0] - mt) * (p[1] - ml)
                            for p in pts) / var
                if slope >= 0.008:
                    inter = ml - slope * mt
                    t_cross = (base + 0.10 - inter) / slope
                    refined_t = t_cross - 2.0
                    # the extrapolation is self-limiting: at the detected
                    # onset the level is near base+0.15, so it can only
                    # walk back about (0.15-0.10)/slope + 2 days
                    refined_t = max(refined_t, T[idx] - 12.0)
                    refined_t = min(refined_t, T[idx])
                    for j in range(idx, -1, -1):
                        if T[j] <= refined_t:
                            return j
                    return 0
        return refine_walkback(idx)

    # Spike: rose a lot, then came back most of the way toward baseline,
    # with a genuine multi-reading, multi-day elevation.
    if (end_level < base + END_RETURN_LOG
            and peak_level - end_level > PEAK_DROP_LOG
            and peak_level - base > 0.45):
        exc = [j for j in range(onset_idx, m) if Y[j] > base + 0.30]
        if len(exc) >= 6 and (T[exc[-1]] - T[exc[0]]) >= 2.5:
            return "spike_recovery", T[refine_walkback(onset_idx)]
    # 0.12, not 0.15: the crossing was already confirmed, and the
    # local baseline can sit a little high after a small step with an
    # overshoot (its level curve lags), so a genuine small step must not
    # be discarded on a hair's breadth
    if end_level < base + 0.12:
        return "no_change", None
    if trans_days > TRANSITION_DAYS:
        return "sustained_rise", T[refine_rise(onset_idx)]
    if trans_days < 4.0:
        # the 9-day level curve lags a small step by days; the short
        # median crosses near the true onset, so walk the onset back to
        # it (higher threshold: the pre-step level can sit near base)
        return "step_stable", T[refine_walkback(onset_idx, 0.12, 0.05)]
    # 4-7 day transition: tie-break on whether the level keeps climbing.
    third = max(1, post_n // 3)
    first_third = median(Y[onset_idx:onset_idx + third])
    last_third = median(Y[-third:])
    if last_third - first_third > CHANGE_LOG:
        return "sustained_rise", T[refine_rise(onset_idx)]
    return "step_stable", T[refine_walkback(onset_idx, 0.12, 0.05)]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        return 1
    name = ins[0]
    stem = name[:-3]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = t[len(t) // 2]
        onset = min(max(onset, t[0]), t[-1])
    else:
        onset = None
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
