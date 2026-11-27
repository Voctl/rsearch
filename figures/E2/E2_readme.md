# E2 statistical figures and notes

## Source and validation
- Source: the supplied terminal capture containing `results/E2_affinity.csv`.
- Parsed observations: 120 rows, 30 paired repetitions, 60 unique invocations.
- Both CPU masks and `cpu_strict=True` are present in every row; no missing throughput observations were found.
- Figures use a white background and black/gray marks for grayscale printing. PNGs are 320 dpi; SVGs are vector exports.

## Main paired results
Effect is defined as `(SMT_2cores / physical_4cores - 1) * 100`, calculated within each repetition. The reported point estimate is the median of the 30 paired percentage effects. The 95% interval is a percentile bootstrap interval for that median (100,000 resamples; seed 2711).

| Metric | 4 physical cores median | 2 cores + SMT median | Median paired effect | 95% bootstrap CI |
|---|---:|---:|---:|---:|
| Prompt processing | 54.15 tok/s | 40.70 tok/s | -24.88% | [-24.94%, -24.66%] |
| Generation | 13.46 tok/s | 14.41 tok/s | +7.01% | [6.94%, +7.05%] |

- Wilcoxon signed-rank (two-sided, exact): PP p = 1.86e-09; TG p = 1.86e-09.
- Exact sign test (two-sided): PP p = 1.86e-09; TG p = 1.86e-09.
- Direction consistency: 30/30 pairs for each metric.

## Important interpretation notes
1. The first 0x0F prompt-processing invocation is 79.51 tok/s, while subsequent 0x0F observations are near 53–54 tok/s. It is retained in all-pair analysis and explicitly marked in the figures. The median paired effect is robust to this point; the arithmetic mean is not.
2. The dataset contains temperatures, but it does **not** contain recorded CPU frequency, package power, RAPL energy, PL1/PL2 limit flags, or throttling counters. Therefore, this CSV alone supports describing a first-invocation transient and observed temperatures, but does not independently prove that PL1 caused it. Attribute it to PL1 only if a separate telemetry log supports that mechanism.
3. The data show a generation-throughput advantage under this exact two-core-plus-SMT placement. They do not, by themselves, prove that generation is memory-bound. Treat memory-bound as a hypothesis unless supported by memory-bandwidth or hardware-counter measurements.
4. The experiment uses one CPU, one model/quantization, one prompt length, one generation length, one thread count, and one software/hardware setup. Do not generalize the effect to all CPUs or LLM workloads.

## Figure guide
- `fig1_paired_raw`: raw throughput observations with within-pair links; the startup transient is marked with a star.
- `fig2_paired_effect`: per-pair percentage effect with median and 95% bootstrap interval.
- `fig3_invocation_order`: performance plotted by chronological invocation order to expose order effects and drift.

## Suggested paper wording
"On the tested i7-10510U system, the 2-core-plus-SMT placement reduced median prompt-processing throughput by 24.88% relative to four physical cores, while increasing median generation throughput by 7.01%. The direction of the paired effect was consistent across all 30 repetitions. A high first-invocation prompt-processing result was retained and identified as a startup transient; its presence did not materially change the median paired effect."


## Reproducibility
Run `python3 scripts/e2/plot_affinity.py` from the repository root after installing `requirements.txt`.
