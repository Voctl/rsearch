# rsearch: source-data audit and preliminary analysis

**Audit input:** `rsearch-audit-input.tar.gz` supplied by the experiment owner  
**Analysis script:** `scripts/analysis/audit_and_plot.py`  
**Raw-data integrity:** every entry in the supplied `MANIFEST.sha256` passed verification.

## 1. Dataset inventory and integrity

| Dataset | Rows (PP/TG observations) | Benchmark invocations | Repetitions per condition |
|---|---:|---:|---:|
| A-clean | 640 | 320 | 20 |
| E1-tail | 600 | 300 | 50 |
| Stability clean | 40 | 20 | 20 |
| Stability noisy / Firefox | 40 | 20 | 20 |
| E2 CPU affinity | 120 | 60 | 30 paired repetitions |
| Pilot | 24 | 12 | 2 per configuration |
| **Total** | **1,464** | **732** | |

Each invocation contributes one prompt-processing (PP) row and one token-generation (TG) row. All datasets contain the expected PP/TG pairs. The audit found no duplicate logical measurement keys, incomplete invocations, or missing `tok_s` / `n_tokens` fields. See `analysis/data_validation.csv` for machine-readable results.

The pilot dataset is exploratory and is not pooled into primary inferential analyses because it has only two repetitions per configuration.

## 2. Main benchmark experiments

A-clean contains 4 model/quantization variants × 4 thread settings (1, 2, 4, 8) × 20 repetitions. E1-tail contains two 1B quantizations × 3 thread settings (6, 7, 8) × 50 repetitions. Together these produce 44 model/thread/metric groups for descriptive and precision-planning analysis.

Per-group means, medians, standard deviations, coefficients of variation, quartiles, 95% Student-t confidence intervals for means, and order correlations are available in `analysis/experiment_group_summary.csv`.

## 3. Preliminary sample-size planning

For each of the 44 A-clean/E1-tail groups, the script estimates the smallest repetition count for which a two-sided 95% Student-t confidence interval for the mean has a relative half-width of at most 5% or 2%. The variance input is the observed sample standard deviation for that same configuration.

- All 44 groups have estimated 95% mean-CI half-widths below 5% at their observed sample sizes.
- 42/44 groups are below 2% at their observed sample sizes.
- The largest estimated count for a 5% target is 10 repetitions; for a 2% target it is 48 repetitions.
- The highest-variance A-clean cases include 1B Q4_K_M with 8 threads (PP CV 6.86%) and 1B Q8_0 with 8 threads (PP CV 5.15%).

A second, empirical check resamples runs with replacement **within each configuration** and measures the 95% spread of the resulting sample means. It does not pool model/thread configurations. The bootstrap spread reached the 5% target in 44/44 groups (maximum first-reaching n=4) and the 2% target in 43/44 groups (maximum first-reaching n=19; one group did not reach 2% by its observed n=20). The corresponding group-level results are in `analysis/bootstrap_sample_size_by_group.csv`, and dataset-separated learning curves are in `analysis/bootstrap_sample_size_curve.csv` / Figure 1b. This complements the t-based calculation but inherits the assumption that the observed runs represent the future run distribution.

**Interpretation:** these are variance-based planning estimates, not a universal rule that 2, 3, or 20 repetitions always suffice. They assume approximately stationary, independent runs and a Student-t interval for the mean, while the empirical bootstrap assumes the observed run distribution is representative. The estimate is conditional on this one machine, these workloads, and the observed run variability. Heavy-tail observations and time dependence still need sensitivity review before a final paper claim.

## 4. Stability clean/noisy comparison: exploratory only

| Metric | Clean median (tok/s) | Clean CV | Noisy median (tok/s) | Noisy CV | Noisy/Clean CV ratio |
|---|---:|---:|---:|---:|---:|
| PP | 136.68 | 2.28% | 60.79 | 27.50% | 12.08× |
| TG | 21.58 | 1.53% | 17.21 | 13.37% | 8.72× |

The observed noisy-session CV is higher in both PP and TG. However, these are separate, non-randomized sessions rather than paired or interleaved conditions. Absolute throughput also differs markedly between sessions. The noisy CSV records `mean_mhz_before`, a pre-invocation frequency reading, while the clean CSV records `mean_mhz_during`, sampled during the benchmark. The noisy CSV also lacks load average and background CPU-busy telemetry. Therefore, the data support a descriptive session contrast but do **not** isolate a causal Firefox/background-load effect. Do not present the CV ratio as a causal effect estimate.

## 5. E2 CPU affinity / SMT: re-analysis of original CSV

The supplied local `E2_affinity.csv` has 120 rows, 30 pair IDs, and 60 invocation orders. The 30 pairs use both placement orders (physical-first: 19; SMT-first: 11). All rows use 4 threads and `cpu_strict=True`; placement masks match the labels (`0x0F` and `0x33`).

| Metric | 4 physical cores median | 2 cores + SMT median | Median paired effect | 95% percentile-bootstrap CI |
|---|---:|---:|---:|---:|
| PP | 54.15 tok/s | 40.70 tok/s | -24.88% | [-24.94%, -24.66%] |
| TG | 13.46 tok/s | 14.41 tok/s | +7.01% | [6.94%, +7.05%] |

Both metrics move in the same direction in all 30 pairs. Exact two-sided Wilcoxon signed-rank and sign-test p-values are 1.86e-09 for PP and 1.86e-09 for TG. The first physical-core PP observation (79.508 tok/s) is retained; excluding pair 1, the median paired effect is -24.87% for PP and 7.01% for TG.

### E2 corrections required in prior notes

- The first physical-core invocation starts at 59°C and ends at 58°C. Across the full CSV, pre-run temperatures range from 47°C to 59°C; post-run values range from 57°C to 59°C. The earlier note claiming all pre-run temperatures were 47–49°C is inconsistent with this original CSV.
- The E2 CSV does not contain CPU-frequency samples, package-power/energy telemetry, or PL1/PL2 throttle-event counters. The transient is observable, but a PL1 mechanism is not proven by this CSV alone.
- A +7% generation result does not prove that the generation workload is memory-bound. That requires hardware-counter or memory-bandwidth evidence.

## 6. Threats to validity and missing metadata

1. **Single machine:** all results come from one Intel Core i7-10510U laptop running Void Linux. External validity is limited.
2. **Session/power-state effects:** the stability sessions differ in absolute throughput and do not use identical telemetry. E2 records temperature and policy settings but not frequency or energy telemetry.
3. **Outliers:** some A-clean/E1-tail groups contain observations far from their group medians. They are retained. Any exclusion would require a predeclared, measurement-independent rule; sensitivity analysis is preferable.
4. **Sample-size assumptions:** the t-based planning calculation relies on the observed SD and a stationary-run assumption. It should be supplemented by bootstrap/subsampling and serial-order diagnostics before drawing strong recommendations.
5. **Build provenance:** the E2 summary identifies llama.cpp build 12786 and commit `fd4b137e3`; the archive does not provide full build details for A-clean/E1/stability. Exact compiler/build flags and model-file hashes are still missing.
6. **Model provenance:** GGUF weight files were not included, and the archive does not contain model SHA-256 hashes or source/license manifest.
7. **System snapshot:** exact kernel release, BIOS/firmware, microcode, compiler version/build flags, power source state for each session, and command lines for the stability sessions are not fully documented in the archive.

## 7. Files generated

- `analysis/data_validation.csv`
- `analysis/experiment_group_summary.csv`
- `analysis/sample_size_planning.csv`
- `analysis/bootstrap_sample_size_by_group.csv`
- `analysis/bootstrap_sample_size_curve.csv`
- `analysis/stability_descriptive_comparison.csv`
- `analysis/E2_paired_reanalysis.csv`
- `figures/overview/fig1_sample_size_planning.{png,svg}`
- `figures/overview/fig1b_bootstrap_sample_size_curve.{png,svg}`
- `figures/overview/fig2_cv_by_configuration.{png,svg}`
- `figures/overview/fig3_thread_scaling_pp.{png,svg}`
- `figures/overview/fig3_thread_scaling_tg.{png,svg}`
- `figures/overview/fig4_stability_sessions.{png,svg}`
- `figures/E2/fig1_paired_raw_original_csv.{png,svg}`
- `figures/E2/fig2_paired_effect_original_csv.{png,svg}`
- `figures/E2/fig3_invocation_order_original_csv.{png,svg}`

All plots use a white background and black/gray marks for grayscale publication. PNGs are exported at 320 dpi; SVGs are vector files.

## 8. Current publication decision

The data are sufficient to begin a full manuscript draft, but not yet to claim a submission-ready replication package. Add the missing system/build/model metadata, review sample-size sensitivity, and rewrite the stability comparison as exploratory. Preserve all raw measurements, including outliers.
