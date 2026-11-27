# How Many Runs Does a Tokens-Per-Second Claim Need? An Empirical Study of Variability in CPU Benchmarks of Quantized LLM Inference

**Manuscript status:** Draft v0.1, derived from the supplied raw CSV files. Not submission-ready. Items requiring author confirmation are marked **[TO CONFIRM]** or **[MISSING]**.

**Target venue under consideration:** *Empirical Software Engineering*.

## Abstract

Performance claims for quantized large language model (LLM) inference are often reported as throughput values, yet the number of repeated measurements needed to support such claims is not always clear. This study examines run-to-run variability in CPU-based LLM inference benchmarks and estimates the number of repetitions associated with two relative precision targets. We analyze 1,464 prompt-processing and token-generation observations from 732 benchmark invocations on a single Intel Core i7-10510U laptop running Void Linux. The primary datasets comprise 20 repetitions for 32 model/thread configurations and 50 repetitions for 12 additional high-thread-count configurations, covering Llama 3.2 1B and 3B models in Q4_K_M and Q8_0 quantizations. A plug-in Student-t confidence-interval analysis estimates that at most 10 repetitions are required to attain a 95% mean-interval half-width of 5% across the 44 primary model/thread/metric groups; a 2% target requires as many as 48 repetitions in the highest-variability group. An empirical within-configuration bootstrap reaches the 5% target in all 44 groups by at most four resampled observations, while the 2% target is reached in 43 groups by at most 19 observations and is not reached for one high-variability group within its 20-observation sample. These estimates are conditional on the observed run distributions and the tested platform, not universal repetition rules. In a separate randomized paired CPU-affinity experiment (30 pairs), placing four benchmark threads on two physical cores with SMT changes median paired prompt-processing throughput by -24.88% (95% bootstrap CI [-24.94%, -24.66%]) and generation throughput by +7.01% (95% CI [6.94%, 7.05%]) relative to four distinct physical cores. A separate clean/noisy session comparison shows substantially higher observed coefficients of variation in the noisy-labelled session, but its non-randomized, non-paired design does not identify a causal background-process effect. We provide raw observations, analysis scripts, and grayscale publication figures in a public replication repository. The results illustrate why benchmark repetition counts should be selected from workload-specific variability estimates and why execution order, CPU placement, and measurement provenance should be documented.

**Keywords:** performance measurement; benchmarking; large language models; quantization; CPU inference; measurement variability; confidence intervals; replication package

---

## 1 Introduction

The performance of a local LLM is frequently summarized using tokens per second. This metric is intuitive and useful, but a single throughput number can hide variation caused by runtime state, CPU scheduling, power management, temperature, cache state, workload phase, and the order in which benchmark configurations are executed. A benchmark result is therefore not only a property of a model and a processor. It is an observation produced by a specific workload, software build, configuration, and experimental session.

This issue matters particularly for CPU inference. Consumer laptops often combine a small number of physical cores with simultaneous multithreading (SMT), dynamic frequency scaling, and package-level power constraints. The prompt-processing phase and the token-generation phase also exercise the inference stack differently. Treating a model's performance as one scalar value can therefore obscure both phase-specific behavior and measurement uncertainty.

Prior work on performance evaluation has emphasized the need to account for nondeterminism, uncertainty, and execution order. Kalibera and Jones describe methods for obtaining statistically defensible performance estimates while controlling the time cost of repeated experiments [1]. Georges et al. show why runtime variation and statistical analysis matter when comparing software performance [2]. More recently, Duplyakin et al. demonstrate that trial ordering can interact with system state and bias performance comparisons when order is not considered [3]. These insights motivate an empirical examination of repetition counts and randomized execution order in CPU-based quantized LLM inference.

This study addresses two connected questions. First, how many repeated benchmark invocations are needed for a throughput estimate to attain a chosen relative confidence-interval precision on the tested system? Second, do CPU thread count and placement affect prompt processing and token generation in the same way? We also include an exploratory comparison between two separately collected clean and noisy-labelled sessions to document how large session-level differences can be, while explicitly avoiding a causal interpretation.

The study uses `llama-bench`, the benchmark utility distributed with `llama.cpp`. The tool distinguishes prompt processing (PP), which processes a prompt of a specified length, from token generation (TG), which generates a specified number of tokens [4]. Our collection scripts launch one PP and one TG test per invocation with `-r 1`; repetitions are therefore separate benchmark process invocations rather than multiple internal repetitions averaged into one output record.

### Contributions

This work makes four scoped contributions:

1. It provides a raw dataset of 1,464 throughput observations from 732 CPU benchmark invocations across repeated model, quantization, thread-count, session, and CPU-placement conditions.
2. It estimates per-configuration repetition requirements for relative 95% Student-t confidence-interval half-width targets of 5% and 2%, and cross-checks these estimates using within-configuration bootstrap resampling.
3. It reports a randomized paired CPU-affinity experiment showing different observed SMT-placement effects for prompt processing and token generation on one mobile CPU.
4. It documents limitations exposed by data provenance review, including a non-causal clean/noisy session contrast and an unverified PL1 explanation for a first-invocation transient.

The findings are intentionally bounded to one laptop, one Linux distribution, one LLM family, the tested quantizations, and the recorded workloads. They should not be interpreted as universal properties of SMT, CPU inference, or LLM benchmarking.

## 2 Background and Related Work

### 2.1 Repeated performance measurement

Modern systems exhibit nondeterminism, and repeated measurements are needed to characterize uncertainty rather than report an unqualified point estimate. Kalibera and Jones propose a rigorous benchmarking methodology that uses repeated observations and effect-size confidence intervals to balance statistical quality with experiment time [1]. Georges et al. similarly discuss sources of performance variation and statistical techniques for comparing runtime behavior [2]. The present study focuses on individual `llama-bench` invocations as the sampling unit and estimates precision separately for each model, thread-count, and benchmark-phase configuration.

A key methodological distinction is between a confidence interval calculated from a finite sample and a planning estimate derived from the sample variance. The latter is conditional on the observed variance being representative of future runs. Heavy-tailed observations, session drift, or dependence between runs can undermine that assumption. We therefore report both plug-in Student-t estimates and a resampling-based sensitivity analysis, and we do not present either as a platform-independent run-count rule.

### 2.2 Execution order and system state

The order in which benchmark configurations are executed can matter when earlier runs alter system state. Duplyakin et al. describe this as the ordering trap and show why randomized or otherwise carefully designed trial order is important in systems performance experiments [3]. In our primary benchmark collection, the experiment script shuffles the run plan before executing individual configurations. In E2, the two CPU-placement conditions are randomized within each pair, allowing a paired comparison that is less vulnerable to a simple monotonic session-order effect.

Randomization does not remove every source of bias. It does not, for example, guarantee that frequency, package power, background load, or temperature are identical across all observations. It instead reduces systematic confounding between configuration identity and execution order, provided the assignment procedure is followed and recorded.

### 2.3 CPU inference phases and benchmark tooling

The `llama.cpp` benchmark utility defines prompt-processing and token-generation tests, and supports configurable model, thread, prompt-length, generation-length, repetition, and output parameters [4]. These phases are analyzed separately here because their throughput values and response to CPU placement differ in the observed data. We do not infer a microarchitectural bottleneck solely from a throughput difference. In particular, a generation-throughput increase under SMT placement is not sufficient evidence that the workload is memory-bandwidth-bound; that claim would require additional measurements such as hardware performance counters or memory-bandwidth telemetry.

### 2.4 Reporting and reproducibility

Empirical LLM studies require precise reporting of model versions, configurations, surrounding system design, traces, metrics, and limitations. Recent community-developed guidance for empirical studies involving LLMs in software engineering emphasizes transparent reporting of models, configurations, runtime traces, baselines, and threats to validity [5]. Although the present work studies inference performance rather than an LLM performing a software-engineering task, the same reproducibility concerns apply to model identity, quantization, runtime version, and execution conditions.

## 3 Research Questions

We investigate the following research questions:

- **RQ1: Repetition and precision.** How many independent benchmark invocations are needed to estimate CPU inference throughput within 5% and 2% relative 95% confidence-interval half-widths for the tested model/thread/phase configurations?
- **RQ2: Configuration-dependent variability and scaling.** How does run-to-run variability differ across the tested model, quantization, thread-count, and inference-phase configurations, and how does median throughput scale with thread count?
- **RQ3: CPU placement and SMT.** Under a fixed four-thread benchmark configuration, how does placing threads on four distinct physical cores compare with placing them on two physical cores using both SMT siblings, separately for prompt processing and token generation?
- **RQ4 (exploratory): Session contrast.** What descriptive differences in throughput and variability are observed between the separately collected clean and noisy-labelled sessions, and what prevents a causal interpretation?

RQ4 is explicitly exploratory because the two sessions were not randomized, paired, or interleaved.

## 4 Experimental Design and Methodology

### 4.1 Hardware and software environment

The experiments were conducted on a laptop with an Intel Core i7-10510U processor (4 physical cores, 8 logical CPUs) and 16 GiB LPDDR3-2133 dual-channel memory. The operating system was Void Linux x86_64. The CPU governor recorded in the datasets was `powersave`, and Intel turbo was enabled (`no_turbo=0`). The A-clean and E1-tail datasets record RAPL PL1 and PL2 limits of 51 W. The recorded benchmark backend was CPU-only.

The exact kernel release, BIOS/UEFI version, microcode revision, compiler version, compiler flags, and model-file hashes were not present in the supplied archive. The E2 session notes identify `llama.cpp` build 12786 and commit `fd4b137e3`; this build identifier is not assumed to apply to A-clean, E1-tail, or the stability sessions. These missing details are tracked in `metadata/metadata_gaps.md` and must be recovered where possible before submission.

### 4.2 Models and benchmark workload

The primary benchmark datasets cover four GGUF model variants:

- Llama 3.2 1B Instruct Q4_K_M
- Llama 3.2 1B Instruct Q8_0
- Llama 3.2 3B Instruct Q4_K_M
- Llama 3.2 3B Instruct Q8_0

The benchmark script specifies 512 prompt tokens (`-p 512`) and 128 generated tokens (`-n 128`). Each invocation uses `-r 1` and JSON Lines output (`-o jsonl`), producing one prompt-processing result and one token-generation result. The reported measure is average throughput in tokens per second (`tok_s`) for each test record. `llama-bench` documentation defines PP and TG as separate benchmark types [4].

**[TO CONFIRM BEFORE SUBMISSION]** The exact model source URLs, model-file hashes, historical `llama.cpp` commit/build identifiers for A-clean and E1-tail, and whether all sessions used identical build flags must be added to `metadata/model_manifest.csv` and the environment record. The archived script establishes the command structure, but the complete shell command used to launch each historical experiment was not preserved for every session.

### 4.3 Datasets and sampling design

The analysis uses six raw CSV datasets. Each benchmark invocation contributes one PP row and one TG row.

| Dataset | Conditions | Repetitions | Invocations | Role in analysis |
|---|---|---:|---:|---|
| A-clean | 4 model/quantization variants × 4 thread counts (1, 2, 4, 8) | 20 per condition | 320 | Primary baseline, variability, thread scaling |
| E1-tail | 1B Q4_K_M and Q8_0 × thread counts (6, 7, 8) | 50 per condition | 300 | Primary high-thread-count and tail variability |
| Stability clean | 1B Q4_K_M, 4 threads | 20 | 20 | Exploratory session distribution |
| Stability noisy-labelled | 1B Q4_K_M, 4 threads | 20 | 20 | Exploratory, non-causal session contrast |
| E2 affinity | 1B Q8_0, 4 threads, two CPU masks | 30 randomized pairs | 60 | Paired placement/SMT analysis |
| Pilot | Early 1B/3B Q4_K_M configurations | 2 per configuration | 12 | Exploratory only |

The six datasets contain 1,464 throughput observations from 732 invocations. The pilot is excluded from the primary precision-planning analysis because two repetitions per configuration are insufficient for a stable variance estimate. The primary RQ1/RQ2 analysis combines A-clean and E1-tail only, giving 44 model/thread/phase groups (32 A-clean groups and 12 E1-tail groups).

The A-clean and E1-tail collection scripts construct a run plan across model, thread count, and repetition, then shuffle the plan before execution. This design reduces the risk that a configuration is systematically measured only early or late in a session. The exact random seeds used for all historical sessions are **[MISSING]** and should be recovered from run logs if available. E2 explicitly randomizes the order of the two placement conditions within each pair; its CSV contains 19 physical-first pairs and 11 SMT-first pairs.

### 4.4 CPU-affinity experiment (E2)

E2 compares two four-thread placements on the same 4-core/8-thread CPU:

- `0x0F` (`physical_4cores`): logical CPUs 0, 1, 2, and 3, corresponding to four distinct physical cores.
- `0x33` (`smt_2cores`): logical CPUs 0, 1, 4, and 5, corresponding to two physical cores with both SMT siblings active.

Both conditions use four benchmark threads, `--cpu-strict 1`, the 1B Q8_0 model, 512 prompt tokens, and 128 generated tokens. The experiment contains 30 paired repetitions (60 invocations) with condition order randomized within each pair. The supplied CSV confirms the masks, strict-affinity setting, thread count, and PP/TG pairing for all observations.

### 4.5 Statistical analysis

#### 4.5.1 Descriptive variability

For each dataset/model/thread/phase group, we calculate the mean, median, sample standard deviation, coefficient of variation (CV), quartiles, minimum, maximum, and a two-sided 95% Student-t confidence interval for the mean. CV is defined as 100 × sample standard deviation / absolute mean. We also calculate the Pearson correlation between recorded global invocation order and throughput as a descriptive order diagnostic; this correlation is not treated as a formal test of independence.

#### 4.5.2 Plug-in sample-size planning

For each of the 44 A-clean/E1-tail groups, we use its observed CV as a plug-in estimate of the underlying coefficient of variation. For a candidate repetition count \(n\), the relative half-width of a two-sided 95% Student-t confidence interval for the mean is estimated as:

\[
 h(n) = \frac{t_{0.975,n-1}\,CV}{\sqrt{n}},
\]

where CV is expressed as a proportion and \(t_{0.975,n-1}\) is the Student-t critical value. We find the smallest \(n\) for which \(h(n)\leq 0.05\) and \(h(n)\leq 0.02\). This is a planning calculation that assumes independent, approximately stationary runs and treats the observed CV as a reasonable estimate for future measurements. It is not an observed experiment at every candidate sample size and should not be interpreted as a universal requirement.

#### 4.5.3 Empirical bootstrap sensitivity analysis

As a second estimate, we resample observations with replacement within each individual model/thread/phase group. For each candidate sample size from 2 through the observed group size, we generate 3,000 bootstrap samples, calculate each resampled mean, and take the 2.5th and 97.5th percentiles of the bootstrap-mean distribution. The resulting half-width is divided by the absolute observed group mean and expressed as a percentage. Groups are never pooled across model or thread configurations. The bootstrap can only evaluate sample sizes up to the number of observed runs in that group; unlike the plug-in t calculation, it does not extrapolate beyond the available sample size.

This bootstrap is a resampling sensitivity analysis over the empirical distribution, not a guarantee that future runs are exchangeable with the observed sample. Its behavior at very small sample sizes should be interpreted cautiously, particularly when the observed data contain few tail observations.

#### 4.5.4 Paired E2 effect

For each pair and metric, the percentage effect of SMT placement relative to four physical cores is calculated as:

\[
 e_i = 100\left(\frac{x_{i,SMT}}{x_{i,physical}} - 1\right).
\]

We report the median paired effect and a percentile-bootstrap 95% confidence interval for the median based on 100,000 resamples of the 30 paired effects. We also report exact two-sided Wilcoxon signed-rank and sign-test p-values. All 30 pairs are retained, including the first pair that contains the first physical-core invocation of the session. A sensitivity result excluding that pair is reported only to assess influence, not to justify removing it.

#### 4.5.5 Exploratory stability-session contrast

For the clean and noisy-labelled sessions, we compare descriptive medians and CVs. Since conditions were collected in separate sessions without randomized or paired assignment, these statistics are not treated as causal estimates of a Firefox or background-load effect. The two CSVs also contain different telemetry fields: the noisy file stores `mean_mhz_before`, a pre-invocation frequency sample, while the clean file stores `mean_mhz_during`, sampled during the benchmark. These fields are not interchangeable.

### 4.6 Analysis implementation and artifact availability

The audit and figure-generation script is `scripts/analysis/audit_and_plot.py`. It uses NumPy, SciPy, and Matplotlib and writes machine-readable summary CSVs under `analysis/` and monochrome PNG/SVG figures under `figures/`. The raw CSV files are preserved under `data/raw/`. A SHA-256 manifest from the supplied archive was verified before analysis. The repository URL is <https://github.com/Voctl/rsearch>.

## 5 Results

### 5.1 Data integrity and coverage

All six CSV files passed the structural audit. The analysis found no duplicate logical measurement keys, incomplete PP/TG invocation pairs, or missing throughput/token-count fields. The full dataset contains 1,464 throughput observations representing 732 invocations. Machine-readable validation results are available in `analysis/data_validation.csv`.

### 5.2 RQ1: Repetition counts and relative precision

The primary precision analysis covers 44 model/thread/phase groups from A-clean and E1-tail. With the observed repetition counts (20 for A-clean and 50 for E1-tail), all 44 groups have estimated 95% Student-t mean-interval relative half-widths below 5%. Forty-two of the 44 groups are below 2% at their observed sample sizes.

Using the observed CV as a plug-in estimate, the largest estimated repetition count required to reach a 5% relative half-width is 10. For a 2% target, the largest estimate is 48. The two highest-variance cases are prompt processing for the 1B Q4_K_M and 1B Q8_0 configurations at eight threads. Their observed CVs are 6.86% and 5.15%, respectively. The corresponding 95% Student-t relative half-widths at 20 repetitions are 3.21% and 2.41%.

The within-configuration bootstrap provides a complementary but more restricted view. Its 95% bootstrap-mean spread reaches the 5% target in all 44 groups by at most four resampled observations. It reaches the 2% target in 43 of 44 groups by at most 19 observations. The remaining group is the A-clean 1B Q4_K_M eight-thread PP configuration; its bootstrap half-width at the maximum available sample size of 20 is 2.43%, so the bootstrap analysis cannot demonstrate a 2% target for that group within the observed sample. Unlike the t-based plug-in calculation, this bootstrap does not extrapolate to 48 observations because only 20 were collected in that group.

These methods answer slightly different questions and depend on different assumptions. The t-based result projects the sample variance to larger candidate sample sizes. The bootstrap result asks what resampling the observed empirical distribution suggests up to the sample size already collected. The data therefore do not support a single fixed rule such as “five runs are enough.” A more defensible interpretation is that the number of repetitions depends on the required precision and on the variance of the particular model/thread/phase configuration.

**Figure 1** presents plug-in run-count estimates for each configuration. **Figure 1b** shows bootstrap sample-mean spread as a function of resampled sample size, with A-clean and E1-tail curves kept separate.

### 5.3 RQ2: Configuration-dependent variability and thread scaling

Run-to-run variability differs substantially across configurations and benchmark phases. Across A-clean groups, the median CV is 1.12% for PP and 0.75% for TG; the observed ranges are 0.09–6.86% for PP and 0.08–3.58% for TG. Across E1-tail groups, median CV is 0.51% for PP and 0.17% for TG; the observed ranges are 0.40–0.93% for PP and 0.12–4.69% for TG. The maximum E1-tail TG CV is influenced by a high observation in the 1B Q4_K_M six-thread group. We retain all observations and do not apply post-hoc outlier deletion.

Median throughput does not scale linearly with thread count in every model/phase configuration. For example, in A-clean, 1B Q4_K_M prompt processing reaches a median 3.51× the one-thread median at four threads, then is 3.31× at eight threads. For the same model and phase, generation reaches 1.78× the one-thread median at eight threads. These values illustrate that PP and TG have different scaling curves and that more threads do not guarantee proportional throughput gains. Figure 3 reports per-model speedup curves for both phases.

The high observed CVs in a small number of configurations are particularly important for RQ1: the configurations with the largest variability also require the largest estimated repetition counts to achieve tight relative confidence intervals. The result supports configuration-specific sample-size planning rather than transferring one repetition count from a low-variance case to all configurations.

### 5.4 RQ3: CPU placement and SMT

In E2, four threads placed on two physical cores with SMT (`0x33`) have a median paired prompt-processing effect of -24.88% relative to four distinct physical cores (`0x0F`), with a 95% bootstrap confidence interval of [-24.94%, -24.66%]. For token generation, the median paired effect is +7.01%, with a 95% bootstrap interval of [6.94%, 7.05%]. All 30 pairs have the same direction for both metrics: the two-core SMT placement is slower for PP and faster for TG in every observed pair. Exact two-sided Wilcoxon signed-rank and sign tests both yield p = 1.86 × 10^-9 for each metric.

The first physical-core PP invocation is 79.508 tok/s, substantially higher than the later physical-core observations. It is retained in the primary analysis. Removing the first pair changes the median paired PP effect only from -24.88% to -24.87%, and the TG effect from +7.01% to +7.01%. This sensitivity result indicates that the paired median effect is robust to that pair, but it does not establish why the first observation was unusually high.

The supplied E2 CSV shows that this first physical-core invocation began at 59°C and ended at 58°C. Across E2, pre-run temperatures range from 47°C to 59°C and post-run temperatures from 57°C to 59°C. The earlier note claiming every run began at 47–49°C is therefore inaccurate. E2 does not contain CPU-frequency samples, package-power/energy telemetry, or PL1/PL2 throttle-event counters. Consequently, the proposed explanation involving a transient PL1 power budget is plausible but unverified by the available CSV. Similarly, the observed TG improvement does not prove a memory-bandwidth or cache-locality mechanism.

The E2 result is limited to one 1B Q8_0 model, one prompt length, one generation length, four threads, and one laptop CPU. It should not be generalized to other processors or LLM workloads without replication.

### 5.5 RQ4: Clean/noisy-labelled session contrast (exploratory)

The clean session has PP median 136.68 tok/s and CV 2.28%, whereas the noisy-labelled session has PP median 60.79 tok/s and CV 27.50%. For TG, the corresponding medians are 21.58 and 17.21 tok/s, and CVs are 1.53% and 13.37%. The noisy-to-clean CV ratios are 12.08 for PP and 8.72 for TG.

These are large descriptive differences, but the experiment does not isolate a causal Firefox or background-load effect. The two conditions were collected in separate sessions, not randomized or paired, and the absolute median throughput differs markedly. The noisy CSV lacks `loadavg_before` and background CPU-busy telemetry and records a pre-invocation frequency reading, while the clean CSV records frequency during the benchmark. We therefore treat this comparison as a warning that session conditions and telemetry provenance can differ, not as an estimate of the effect of Firefox.

## 6 Discussion

### 6.1 There is no universal repetition count

The primary result is not that a particular small number of repetitions is always sufficient. Instead, the required repetition count depends on the desired precision and observed variability. In the tested configurations, a 5% relative mean-CI half-width is estimated to require no more than 10 repetitions using the plug-in Student-t method, whereas a 2% target can require up to 48. Two high-variance PP cases remain above 2% relative half-width after 20 observations. These differences show why benchmark protocols should state the precision target and report configuration-level variance rather than only publishing a mean throughput.

The lower repetition counts suggested by the empirical bootstrap should be interpreted carefully. Resampling from a finite observed dataset cannot reproduce unobserved tail events, and the bootstrap method is limited to the largest sample size already collected. It is useful as a sensitivity analysis but should not be used to claim that two or four actual invocations will always suffice. A practical protocol can use an initial pilot to estimate variance, specify a precision target, and then collect additional runs until a predeclared interval-width criterion is reached, while monitoring order and system state.

### 6.2 Benchmark phases should be reported separately

The data show different throughput scales and thread-scaling patterns for PP and TG. An aggregate “tokens per second” value that does not identify the test phase can therefore be misleading. Benchmark reports should specify prompt length, generation length, model and quantization, number of threads, CPU placement, and whether the measure concerns prompt processing or token generation. This is consistent with the separation of PP and TG in `llama-bench` [4].

### 6.3 CPU placement effects are phase-dependent in this case study

E2 shows a pronounced PP penalty and a smaller TG gain under the two-core SMT placement. The paired design and randomized within-pair order strengthen the comparison on this particular test setup. However, the data do not reveal the microarchitectural cause. Additional telemetry such as per-core frequency, package energy, cache-miss counters, memory bandwidth, and a second processor would be needed to test explanations involving compute throughput, shared caches, or memory behavior.

### 6.4 Reproducibility depends on provenance as well as raw data

Raw CSV availability is necessary but not sufficient. The audit found missing historical build identifiers for the primary sessions, missing GGUF hashes and model-source/license records, and incomplete kernel/firmware/compiler metadata. The E2 temperature inconsistency also illustrates why narrative notes must be checked against raw telemetry. A replication package should therefore include not only datasets and analysis code but also exact commands, binary provenance, model identity, machine state, and a clear record of unavailable values. The 2026 community guidelines for empirical LLM studies in software engineering similarly emphasize reporting configurations, system design, runtime traces, and limitations [5].

## 7 Threats to Validity

### 7.1 Construct validity

Tokens per second is a useful throughput measure but does not capture latency distributions, energy efficiency, memory use, first-token latency, or end-to-end application responsiveness. `llama-bench` measurements also do not represent every serving workload, prompt distribution, or user interaction. PP and TG are analyzed separately to reduce construct ambiguity.

### 7.2 Internal validity

The randomized execution order in A-clean/E1-tail and randomized paired order in E2 reduce order confounding, but they do not guarantee identical package power, frequency, cache state, or background workload for all runs. The exact random seeds and full launch commands for some historical sessions were not preserved. E2 did not log frequency or package-power events, so the suspected PL1 explanation for the first invocation remains unverified. The clean/noisy session comparison is not randomized or paired and cannot support causal claims.

### 7.3 Statistical conclusion validity

The plug-in sample-size estimates assume approximately independent, stationary observations and use the observed sample CV as an estimate for future runs. Outliers and dependence can alter the required sample size. The empirical bootstrap resamples from the observed empirical distribution and may underrepresent unobserved tail behavior, especially for small samples. All observations are retained; no post-hoc deletion was applied. The E2 paired tests concern the 30 observed pairs on this machine and are not population-wide evidence across CPUs.

### 7.4 External validity

All experiments were conducted on a single Intel Core i7-10510U laptop running Void Linux. Only Llama 3.2 Instruct models, Q4_K_M and Q8_0 quantizations, and fixed prompt/generation lengths were examined. Results may differ on desktop processors, other CPU microarchitectures, different memory systems, other operating systems, different llama.cpp commits, and other LLM architectures.

### 7.5 Reproducibility and artifact validity

The six raw CSV files and analysis script are publicly available in the repository, and the supplied archive's SHA-256 manifest passed verification. However, model hashes, full build provenance for all sessions, and some system metadata remain missing. These details must be completed or explicitly marked unavailable before claiming full end-to-end reproduction.

## 8 Implications for Benchmark Practitioners

Based on this case study, benchmark authors should:

1. Report repetition counts per model/thread/phase configuration and provide an uncertainty measure, not only a mean throughput.
2. Choose repetition counts relative to an explicit precision target and estimate variance separately for each configuration.
3. Randomize or counterbalance the order of configuration runs and preserve invocation order in the raw data.
4. Separate prompt-processing and generation measurements, and record prompt length, generation length, thread count, CPU affinity, and model quantization.
5. Preserve the exact benchmark binary/commit, compiler/build flags, model source, model hash, OS/kernel, firmware, governor, turbo, power limits, temperature, frequency, and background-load telemetry where feasible.
6. Treat differences between separately collected sessions as descriptive unless the condition assignment is randomized, paired, or otherwise controlled.
7. Retain outliers and report sensitivity analyses rather than silently removing inconvenient observations.

These recommendations are based on a single-machine case study and should be validated on additional platforms before being generalized.

## 9 Conclusion

This study audits repeated CPU inference benchmark observations and estimates repetition requirements for relative confidence-interval precision targets. Across 44 primary model/thread/phase groups, plug-in Student-t calculations estimate up to 10 repetitions for a 5% relative half-width and up to 48 for a 2% target. An empirical bootstrap reaches the 5% target in all groups and the 2% target in all but one group within the observed sample sizes, but its finite-sample and empirical-distribution limitations prevent treating these numbers as universal guarantees. A randomized paired CPU-affinity experiment finds that the two-core SMT placement is associated with a -24.88% median paired PP effect and a +7.01% TG effect on the tested laptop. A separate clean/noisy session contrast is highly variable but cannot isolate a causal background-process effect.

The central conclusion is that the number of runs needed for a credible tokens-per-second claim is configuration- and precision-dependent. Reproducible inference benchmarking should report run-level data, phase-specific metrics, randomized execution order, uncertainty, and sufficiently detailed machine and software provenance. Future work should replicate the protocol on additional CPU architectures, preserve power/frequency telemetry, and test multiple prompt and generation lengths.

## Data Availability

The raw benchmark measurements, validation results, analysis scripts, and figure-generation code are available in the public replication repository: <https://github.com/Voctl/rsearch>. A versioned archival release with a persistent DOI should be created through Zenodo before submission. **[ADD DOI AND RELEASE TAG AFTER ARCHIVAL RELEASE.]**

## Acknowledgements

**[MISSING: Add acknowledgements, funding statement, and any institutional or equipment support, if applicable.]**

## Declarations

- **Funding:** [MISSING: declare funding or state that no specific grant supported this work.]
- **Competing interests:** [AUTHOR TO CONFIRM.]
- **Author contributions:** [AUTHOR TO COMPLETE.]
- **Ethics approval:** Not applicable to this software performance measurement study, subject to the target journal's requirements.
- **Consent to participate / publish:** Not applicable, subject to the target journal's requirements.

## References

[1] T. Kalibera and R. E. Jones, “Rigorous Benchmarking in Reasonable Time,” in *Proceedings of the 2013 ACM SIGPLAN International Symposium on Memory Management (ISMM)*, 2013, pp. 63–74. https://doi.org/10.1145/2464157.2464160.

[2] A. Georges, D. Buytaert, and L. Eeckhout, “Statistically Rigorous Java Performance Evaluation,” *ACM SIGPLAN Notices*, vol. 42, no. 10, pp. 57–76, 2007. https://doi.org/10.1145/1297105.1297033.

[3] D. Duplyakin, N. Ramesh, C. Imburgia, H. Fathallah Al Sheikh, S. Jain, P. Tekta, A. Maricq, G. Wong, and R. Ricci, “Avoiding the Ordering Trap in Systems Performance Measurement,” in *Proceedings of the 2023 USENIX Annual Technical Conference (USENIX ATC 23)*, 2023, pp. 373–386. https://www.usenix.org/conference/atc23/presentation/duplyakin.

[4] ggml-org, “llama.cpp: llama-bench documentation,” project documentation, accessed 27 November 2026. https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md.

[5] S. Baltes et al., “Guidelines for empirical studies in software engineering involving large language models,” *Empirical Software Engineering*, published online 3 November 2026, vol. 32, article 64 (2027). https://doi.org/10.1007/s10664-026-10922-3.

---

## Author completion notes (remove before submission)

1. Recover exact historical commands and RNG seeds for A-clean and E1-tail, or explicitly state that seeds were not retained.
2. Recover exact llama.cpp commit/build numbers, compiler version, build flags, and kernel/firmware/microcode for each session.
3. Add official model source URLs, licenses, GGUF SHA-256 hashes, and exact model identifiers to the metadata manifest.
4. Verify whether AC power was connected throughout A-clean/E1 and whether frequency governor, turbo state, and power limits were stable throughout.
5. Decide whether the clean/noisy session contrast belongs in the main paper or appendix; do not make causal claims from it.
6. Correct all earlier E2 notes that state every pre-run temperature was 47–49°C. The original CSV shows 59°C for the first physical-core invocation.
7. Do not state that PL1 caused the first-invocation transient or that TG is memory-bound without additional telemetry.
8. Conduct a second independent code review of the analysis script and verify every table/figure against the raw CSV files.
9. Consider a power analysis or sequential stopping-rule simulation with a predeclared stopping criterion as future work. Do not claim the current data validate all possible sequential stopping procedures.
10. Check the current *Empirical Software Engineering* author instructions, article type, length, reference style, and open-science requirements immediately before submission.
11. Assess the journal fit with the editors or an advisor. EMSE describes itself as a forum for applied software-engineering research with a strong empirical component; the manuscript should therefore foreground the benchmark-methodology contribution and practical implications, rather than read as only a hardware-topology comparison.
