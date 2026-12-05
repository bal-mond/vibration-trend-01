import json, os, statistics as st

def md(a):
    return st.median(a)

def ols(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b

def hinge(t, v, c):
    m = len(t)
    lo = max(0, c - 50)
    hi = min(m, c + 15)
    if hi - lo < 15:
        return None
    best = None
    for s in range(lo + 5, c + 1):
        pre = v[lo:s]
        if len(pre) < 5:
            continue
        B = sum(pre) / len(pre)
        pt = t[s:hi]
        pv = v[s:hi]
        if len(pt) < 3:
            continue
        f = ols(pt, pv)
        if not f or f[1] <= 0:
            continue
        a, b = f
        sse = sum((x - B) ** 2 for x in pre) + sum((y - (a + b * x)) ** 2 for x, y in zip(pt, pv))
        if best is None or sse < best[0]:
            best = (sse, s)
    if best is None:
        return None
    sse, s = best
    fl = sum(v[lo:hi]) / (hi - lo)
    ssef = sum((x - fl) ** 2 for x in v[lo:hi])
    imp = 1 - sse / ssef if ssef > 0 else 0
    return t[s], imp

def solve(ts, vs):
    M = md(vs)
    act = [(a, b) for a, b in zip(ts, vs) if b >= 0.3 * M]
    if act:
        ma = md([b for _, b in act])
        act = [(a, b) for a, b in act if b >= 0.05 * ma]
    m = len(act)
    if m < 15:
        return "insufficient_data", None
    t = [a for a, _ in act]
    v = [b for _, b in act]
    if t[-1] - t[0] < 14:
        return "insufficient_data", None
    c = list(v)
    for i in range(1, m - 1):
        m3 = md([v[i - 1], v[i], v[i + 1]])
        if v[i] > 1.5 * m3 and v[i] > 1.5 * v[i - 1] and v[i] > 1.5 * v[i + 1]:
            c[i] = m3
    v = c
    base = md(v[:max(5, m // 5)])
    W = max(3, min(31, m // 25))
    ps = [0.0]
    for x in v:
        ps.append(ps[-1] + x)
    sm = []
    for i in range(m):
        a = max(0, i - W // 2)
        b = min(m, i + W // 2 + 1)
        sm.append((ps[b] - ps[a]) / (b - a))
    sr = [x / base for x in sm]
    rr = [x / base for x in v]
    eps = []
    i = 0
    while i < m:
        if sr[i] >= 1.12:
            a = i
            while i < m and sr[i] >= 1.12:
                i += 1
            eps.append([a, i - 1])
        else:
            i += 1
    mg = []
    for e in eps:
        if mg and t[e[0]] - t[mg[-1][1]] < 6:
            mg[-1][1] = e[1]
        else:
            mg.append(e)

    def pk(e):
        s = sorted(sr[e[0]:e[1] + 1])
        return s[int(0.9 * (len(s) - 1))]

    subs = [e for e in mg if e[1] - e[0] + 1 >= 4 and t[e[1]] - t[e[0]] >= 3 and pk(e) >= 1.15]

    def rule_c():
        L = None
        for i in range(m - 1, -1, -1):
            if rr[i] < 1.10:
                L = i
                break
        if L is None:
            return False
        tail = list(range(L + 1, m))
        if not 2 <= len(tail) <= 5:
            return False
        tr = [rr[i] for i in tail]
        if min(tr) < 1.12 or md(tr) < 1.20:
            return False
        return t[-1] - (t[L] + t[L + 1]) / 2 < 7

    if not subs:
        return ("insufficient_data", None) if rule_c() else ("no_change", None)
    if len(subs) >= 3:
        sp = sorted(t[e[1]] - t[e[0]] for e in subs)
        if sp[-1] < 2 * sp[-2]:
            return "no_change", None
    E = max(subs, key=lambda e: (pk(e), e[1]))
    a, b = E
    peak = pk(E)
    late = md(sr[-max(5, m // 6):])
    rec = late < 0.75 * peak and late < 1.45
    ci = next((i for i in range(a, b + 1) if sr[i] >= 1.30), max(range(a, b + 1), key=lambda i: sr[i]))
    i0 = a
    while i0 > 0 and sr[i0 - 1] >= 1.03:
        i0 -= 1
    wb = t[i0]
    hg = hinge(t, v, ci)
    if rec:
        cnt = 0
        f0 = None
        f1 = None
        for i in range(a, b + 1):
            if rr[i] >= 1.15:
                cnt += 1
                if f0 is None:
                    f0 = t[i]
                f1 = t[i]
        pre = v[:20]
        pm = md(pre)
        mad = md([abs(x - pm) for x in pre]) * 1.4826 / base
        ok = cnt >= 6 and f0 is not None and f1 - f0 >= 7 and peak >= 1 + 2 * mad
        if not ok:
            return ("insufficient_data", None) if rule_c() else ("no_change", None)
        on = hg[0] if hg and abs(wb - hg[0]) > 4 and hg[1] > 0.35 else wb
        post = [x for x in t if x >= on]
        if len(post) < 6 or t[-1] - on < 12:
            return "insufficient_data", None
        return "spike_recovery", on
    if m - a < 6 or t[-1] - t[a] < 12:
        return "insufficient_data", None
    pre = [v[i] for i in range(m) if t[i] < t[a] - 3]
    post = [v[i] for i in range(m) if t[i] >= t[a]]
    if len(pre) >= 5 and len(post) >= 5:
        mp = md(pre)
        mq = md(post)
        sp_ = md([abs(x - mp) for x in pre]) * 1.4826
        sq = md([abs(x - mq) for x in post]) * 1.4826
        se = ((1.2533 * sp_ / len(pre) ** 0.5) ** 2 + (1.2533 * sq / len(post) ** 0.5) ** 2) ** 0.5
        if mq - mp <= max(3 * se, 0.04 * mp):
            return "no_change", None
    j = a
    last = a
    run = 0
    while j > 0:
        if sr[j - 1] >= 1.03:
            last = j - 1
            run = 0
            j -= 1
        else:
            run += 1
            if run > 3:
                break
            j -= 1
    wbt = t[last]
    spre = md(sr[:max(5, m // 5)])
    if hg and hg[1] >= 0.85 and hg[0] >= t[a] - 2:
        ron = hg[0]
    elif hg and abs(wbt - hg[0]) <= 6:
        ron = (wbt + hg[0]) / 2
    elif hg and abs(spre - 1) > 0.04:
        ron = hg[0]
    else:
        ron = wbt
    son = hg[0] if hg and abs(wb - hg[0]) > 4 and hg[1] > 0.35 else wb
    S = t[-1] - ron
    rise = False
    if S >= 20:
        A = [v[i] for i in range(m) if ron + 0.15 * S <= t[i] <= ron + 0.45 * S]
        B = [v[i] for i in range(m) if t[i] >= ron + 0.70 * S]
        if len(A) < 3 or len(B) < 3:
            post = [v[i] for i in range(m) if t[i] >= ron]
            h = len(post) // 2
            A = post[:h]
            B = post[h:]
        if len(A) >= 3 and len(B) >= 3:
            mA = md(A)
            mB = md(B)
            sA = md([abs(x - mA) for x in A]) * 1.4826
            sB = md([abs(x - mB) for x in B]) * 1.4826
            se = (1.2533 * sA / len(A) ** 0.5) ** 2 + (1.2533 * sB / len(B) ** 0.5) ** 2
            se = se ** 0.5
            rise = (mB - mA) > max(2.5 * se, 0.04 * mA) and mB / mA > 1.05
    if rise:
        return "sustained_rise", ron
    return "step_stable", son

def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    fs = sorted(f for f in os.listdir(ind) if f.endswith(".in"))
    if not fs:
        return
    fn = fs[0]
    d = json.load(open(os.path.join(ind, fn)))
    lab, on = solve(d["timestamps"], d["values"])
    os.makedirs(outd, exist_ok=True)
    with open(os.path.join(outd, fn[:-3] + ".out"), "w") as f:
        f.write(json.dumps({"label": lab, "onset_time": on}))

main()
