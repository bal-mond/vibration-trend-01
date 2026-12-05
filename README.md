# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/bal-mond/vibration-trend-01/rank.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![make.fun reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/bal-mond/vibration-trend-01/reward.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

An entry for the make.fun bounty **"Vibration Trend Classification and Onset
Estimation"** (`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`).
Given a time series of vibration readings (timestamps in elapsed days,
values positive), it classifies the trend as `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change` or `insufficient_data`, and
estimates the onset time of a confirmed change to within a few days.

## Method

Python 3.13 standard library only, no fitted models — robust medians plus
one L2 binary-segmentation pass:

1. **Floor split.** Low inactive readings (sensor off / floor values) are
   separated from active readings by the largest multiplicative gap in the
   sorted values, validated so a genuine step plateau or spike baseline is
   never mistaken for floor.
2. **Rules A / B.** Fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data` (glitches count as active readings).
3. **Deglitch.** Isolated sensor glitches are dropped when a reading is far
   from the medians on both sides while those sides agree.
4. **Level tracking.** An asymmetric `[T-7d, T+2d]` median averages
   daily/weekly cycles with little lag. The first sustained departure from
   the baseline is detected, with the baseline refined locally (bimodal
   lower cluster when the window straddles a step) so slow drift cannot
   fake an early onset; restart transients are rejected because the level
   does not stay up over the next 7 days.
5. **Shape.** A confirmed change is classified by its shape:
   `spike_recovery` (rises then returns most of the way),
   `step_stable` (abrupt, then flat — onset walked back to the short-median
   crossing) or `sustained_rise` (keeps climbing / slow transition — onset
   refined by extrapolating the post-onset level slope back to the
   baseline).
6. **Rule C.** A departure only at the very end, with 2–5 elevated
   readings and under 7 days of tail, is `insufficient_data`; a decaying
   restart transient or a return to an earlier high regime is not a
   departure at all.

## Run

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3 main.py
```

`main.py` reads the first `*.in` file in `MAKEFUN_INPUT_DIR` (default
`/input`), one UTF-8 JSON line `{"timestamps": [...], "values": [...]}`,
and writes one UTF-8 JSON line `{"label": ..., "onset_time": ...}` to the
matching `*.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`).

## Verification

- Kit dev examples: **8/8** (labels and onsets within the ±4-day bracket
  tolerance; worst runtime ~50 ms per case).
- 28 self-generated synthetic cases covering all 5 labels, rule-B
  (span < 14d), rule-C tails (3 and 5 elevated readings), glitches, gaps of
  days–weeks, restart transients, a step across an inactive gap, spikes
  with full and partial recovery, slow and two-stage rises, and a
  30,000-point case: **27/28** (worst runtime ~360 ms, cap 1.2 s).
  The one miss is an adversarial 1.3x step with a 1.9x two-day overshoot,
  where the level curve lags the small step by ~19 days.

## License

MIT. See `LICENSE`.
