# Raw benchmark data

Raw CSV files should be committed unchanged. Do not edit raw observations by hand.

Files in this directory:

- `A_clean.csv`
- `E1_tail.csv`
- `stability_noisy_firefox_1b_q4_t4.csv`
- `stability_clean_1b_q4_t4.csv`
- `E2_affinity.csv`
- `E3_pinning.csv`
- `E4_bgload.csv`
- `E5_headroom.csv`

Record any excluded or failed invocations in an accompanying note. Keep an
immutable copy of each original CSV.

## Annotations (all rows retained, none excluded)

- `E5_headroom.csv`, invocation `order=1` (t=4, bg=1): `idle_wait_s` = 62.1 s because
  repository operations (git, `sha256sum -c`) were running on the benchmark machine when
  the series started. The row is retained. Its PP value (96.2 tok/s vs. condition median
  66.3 tok/s) is the only high outlier in that series; medians are unchanged without it
  and the sensitivity is reported in the analysis.
- Operating rule from E5 on: no other operations on the benchmark machine while a series
  is running.
