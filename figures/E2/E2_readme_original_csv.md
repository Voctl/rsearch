# E2 re-analysis from original local CSV

## Integrity
- Original file: `data/raw/E2_affinity.csv`
- Rows: 120 (30 repetitions × 2 placements × 2 metrics)
- Invocations: 60; randomized pair order: 19 physical-first and 11 SMT-first
- Masks verified: `0x0F` for `physical_4cores`, `0x33` for `smt_2cores`
- `cpu_strict=True`, threads=4 on every row

## Paired results

| Metric | Physical median | SMT median | Median paired effect | 95% percentile bootstrap CI | Exact Wilcoxon p | Exact sign p |
|---|---:|---:|---:|---:|---:|---:|
| PP | 54.15 | 40.70 | -24.88% | [-24.94%, -24.66%] | 1.86e-09 | 1.86e-09 |
| TG | 13.46 | 14.41 | +7.01% | [6.94%, +7.05%] | 1.86e-09 | 1.86e-09 |

Every pair has the same effect direction for each metric. The first physical-core PP observation (79.508 tok/s) is retained. Excluding pair 1, the median paired effects are -24.87% PP and 7.01% TG.

## Temperature correction

The first physical-core invocation starts at 59°C and ends at 58°C. Across all E2 observations, pre-run temperature ranges from 47°C to 59°C, and post-run temperature ranges from 57°C to 59°C. Therefore, the previous claim that all runs began at 47–49°C is inaccurate.

## Interpretation limits

E2's CSV does not include CPU-frequency, package-power, RAPL-energy, PL1/PL2 limit-event, or throttling-counter telemetry. A first-invocation transient is observed, but attribution to the 51 W PL1 budget needs a separate contemporaneous telemetry source. Similarly, a TG advantage does not by itself prove memory-bound behavior. Results are limited to this CPU, model, quantization, prompt/generation lengths, and four-thread placement comparison.
