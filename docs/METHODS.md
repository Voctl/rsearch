# Methods and statistical definitions

This document defines every quantity that appears in [`RESULTS.md`](RESULTS.md) and in `analysis/report_tables/*.csv`. The numbers themselves are produced by `scripts/analysis/make_report.py`; nothing here is a result.

## 1. Measurement object

- Tool: `llama-bench` from llama.cpp, build 12786, commit `fd4b137e3` (CPU backend only; see `metadata/llama_cpp_commit.txt`).
- One **invocation** = one process start with `-p 512 -n 128 -r 1 -o jsonl`. It emits two rows: `pp` (prompt processing, 512 tokens) and `tg` (token generation, 128 tokens). The unit is tokens per second (`tok_s`).
- One invocation per (configuration, repetition) rather than `-r N` inside one process. This keeps repetitions independent (fresh process, fresh thread pool) and makes between-invocation variability observable. The cost is that process start-up effects (page cache, first-touch memory) are part of what is measured; a throwaway warm-up invocation per model is run before E3–E5 (`--warmup 2`).
- Models: Llama-3.2-1B-Instruct and 3B-Instruct, quantizations Q4_K_M and Q8_0. SHA-256 digests are in `metadata/model_hashes.txt`.

## 2. Machine and operating conditions

Intel Core i7-10510U (4 cores / 8 logical CPUs; CPU *i* and *i*+4 are SMT siblings, from `lscpu -e`), 16 GiB LPDDR3-2133 dual-channel (theoretical peak about 34.1 GB/s), Void Linux, kernel 6.18.64_1, no swap. Governor `powersave` (intel_pstate), turbo enabled (`no_turbo=0`), RAPL PL1 = PL2 = 51 W. Governor and `no_turbo` are written into every row.

## 3. Design principles

1. **Randomized order.** The list of (configuration, repetition) items is shuffled with a fixed seed (`--seed`) so that slow drift (thermal state, background activity) is not confounded with a configuration.
2. **Cool-down.** 20 s sleep after every invocation (5 s in the pilot).
3. **Idle gating (E3–E5).** Before each invocation the script waits until system-wide CPU busy ≤ 1.5 % (1 s windows, from `/proc/stat`), up to 120 s. The waited time is `idle_wait_s`; the busy value that released the gate is `bg_cpu_busy_pct`.
4. **Nothing is deleted.** Outliers, slow invocations and operator-interference events stay in the raw CSV. Sensitivity analyses are labelled as such.
5. **Raw files are immutable.** `data/raw/SHA256SUMS` pins them; analysis scripts only read.

## 4. Placement and load mechanisms

| Mechanism | Command-line form | Meaning |
|---|---|---|
| Unpinned | no placement option | OS scheduler decides |
| Strict mask | `--cpu-mask 0x0F --cpu-strict 1` | llama.cpp pins its worker threads; 0x0F = CPUs 0–3 (four distinct physical cores), 0x33 = CPUs 0,1,4,5 (two cores, both SMT siblings each) |
| `taskset` | `taskset -c 0-3 llama-bench …` | Process affinity only; threads may migrate inside the set |
| Competing load | `yes > /dev/null` × N | One busy-loop process per unit; started 2 s before the benchmark so that it has ramped up, terminated afterwards; not pinned to any CPU |

## 5. Descriptive statistics

For a group of *n* observations *x*:

- **CV** = 100 · s / |x̄|, with s the sample standard deviation (n − 1).
- **Robust CV** = 100 · 1.4826 · MAD / |median|, MAD = median(|x − median|). Equals CV for normal data; insensitive to a few extreme values.
- **IQR** = Q3 − Q1 (linear-interpolation percentiles).
- **Skewness**: bias-corrected sample skewness.
- **Median CI**: percentile bootstrap, 2,000 resamples with replacement.
- **Low / high outlier**: observation < 95 % or > 105 % of its own group median. This is a reporting threshold, not a removal rule.
- **Group**: observations of the same dataset, model, thread count, placement, load and phase (pp or tg).

## 6. How many repetitions?

Let the target be a relative 95 % half-width *tol* (5 %, 2 %, 1 %).

**Plug-in count.** Smallest *n* such that t(0.975, n − 1) · CV / √n ≤ tol (CV in %, tol in %). It assumes approximately normal observations with stable variance and treats the observed CV as the true CV. It targets the **mean**.

**Empirical count (bootstrap).** For each n = 1 … N (N = observed group size) draw 1,000 resamples of size n with replacement from the group, compute the estimate (mean or median), and record the 95th percentile of |estimate / full-sample estimate − 1|. The empirical count is the smallest n for which this percentile is ≤ tol **for that n and every larger n up to N** (the monotone criterion avoids spurious early crossings). If it is not met at N the count is reported as "not reached". The reference value is the full-sample estimate, so the analysis measures resampling stability, not bias.

The two counts answer different questions. The plug-in count is a statement about the sampling error of a mean under a normal model; the empirical count uses the actual distribution (including outliers) and can target the median.

## 7. Sensitivity analyses

- **First-K invocations.** The first three invocations of A-clean are set aside in a *copy* of the data to see how much the plug-in maximum depends on them. The raw rows and every primary statistic keep them.
- **Pre-run background activity.** An invocation is flagged when `bg_cpu_busy_pct` ≥ 3 % in the 1-s window before it. The 2×2 table (flagged × contains a low outlier in either phase) is tested with Fisher's exact test (two-sided). This is an association in observational data.
- **Cross-session comparison.** The same configuration measured in different sessions is tabulated with medians and CVs; no pooled test is used because sessions are not exchangeable.

## 8. Order and drift diagnostics

Each observation is replaced by its relative deviation from its group median. Within a dataset and phase, Spearman's ρ with invocation order and the difference between the median deviation of the last and first thirds of the series are reported. Order is randomized across configurations, so a drift appears as a monotone relationship.

## 9. Comparing conditions

- **Effect**: 100 · (median_condition / median_reference − 1), with a percentile bootstrap CI of the ratio of medians (2,000 resamples, each group resampled independently).
- **Mann–Whitney U** (two-sided, SciPy defaults) and **Cliff's δ** (P(X>Y) − P(X<Y); thresholds |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, otherwise large).
- **Holm correction** across the comparisons to a shared reference within an experiment and phase. With few repetitions the smallest attainable p-value is limited (20 vs 20: 6.8 × 10⁻⁸ when ranges do not overlap); extremely small p-values are therefore a statement about non-overlap, not about precision of the effect size. Prefer the CI and δ.
- **E2 paired effect**: e_i = 100 · (x_SMT,i / x_phys,i − 1) for each of the 30 pairs; the median with a 100,000-resample percentile bootstrap; exact Wilcoxon signed-rank test on e_i; sign test; a Mann–Whitney check of whether the run order inside a pair (physical first vs SMT first) matters.

## 10. Telemetry

- `temp_before_c`, `temp_after_c`: package temperature (`x86_pkg_temp`) before and after the run; `max_temp_during_c`: maximum of 0.5-s samples during the run (E3–E5).
- `active_mhz` (E3–E5): mean current frequency over the CPUs the benchmark may use (the mask when pinned, otherwise the *k* fastest CPUs, *k* = thread count). `mean_mhz_during` averages all 8 CPUs and is pulled down by idle CPUs.
- `loadavg_before`: 1-min load average; it includes the previous invocation and is not an idle indicator.

## 11. Limits that apply to every result

One laptop, one llama.cpp build, one model family, 512/128 tokens. Sessions differ in absolute throughput. The mechanisms behind SMT, oversubscription and headroom effects are hypotheses: no hardware counters, memory-bandwidth measurements or per-CPU placement of the competing process were recorded. Results must not be generalized to other CPUs, thread libraries or workloads without new measurements.
