# rsearch

Research replication package for the study provisionally titled:

> **How Many Runs Does a Tokens-per-Second Claim Need? Measurement Variability and System-Configuration Effects in CPU Benchmarks of Quantized LLM Inference**

This repository contains raw benchmark observations, analysis code, figures, and manuscript material for CPU-based quantized LLM inference using `llama.cpp` on a Linux laptop.

## Repository status

All nine datasets are in `data/raw/` (pilot, stability clean/noisy, A-clean, E1-tail, E2, E3, E4, E5), pinned by `data/raw/SHA256SUMS`. 2,084 throughput observations from 1,042 benchmark invocations; 0 failed invocations. Outliers are never removed.

| Document | Content |
|---|---|
| [`docs/RESULTS.md`](docs/RESULTS.md) | Generated report: inventory, quality checks, per-group statistics, repetition counts, sensitivity, order effects, SMT/pinning, competing load, cross-session comparison, telemetry |
| [`docs/METHODS.md`](docs/METHODS.md) | Definitions of every statistic and design rule |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | Lab-notebook entry per series, deviations, known issues |
| [`docs/series_commands.md`](docs/series_commands.md) | Exact commands per series |
| [`data/README.md`](data/README.md) | Data dictionary |
| [`analysis/report_tables/`](analysis/report_tables/) | Machine-readable CSV behind every table in RESULTS.md |
| [`analysis/data_audit_report.md`](analysis/data_audit_report.md) | Earlier audit of the first six datasets |

## Key results (generated)

<!-- KEY_RESULTS:START -->
| Finding | Result | Where |
|---|---|---|
| Data | 2,084 observations, 1,042 invocations, 9 datasets | §1 |
| Repetitions for a ±5 % / ±2 % mean CI (plug-in, 44 A-clean + E1 groups) | max 10 / max 48; 42/44 groups already within ±2 % at their observed n | §4.1 |
| Quiet-machine variability (60 groups) | median CV 0.51 %, 90th pct 2.85 %, median robust CV 0.22 % | §4.2 |
| Largest plug-in count with / without the first 3 A-clean invocations | ±2 %: 48 → 14; ±5 %: 10 → 5 | §5.1 |
| A-clean invocations that began with background CPU activity ≥ 3 % | 5/6 contain a low outlier vs. 4/314 of the rest (Fisher p = 2.8e-08) | §5.2 |
| Firefox open vs. clean (separate sessions, descriptive) | PP CV 2.3 % → 27.5 %, median -56 %; TG CV 1.5 % → 13.4 %, median -20 % | §4.3 |
| SMT placement (2 cores × 2 threads vs. 4 cores), E2 paired | PP -24.9 % [-24.9, -24.7], TG +7.0 % [+6.9, +7.1]; same sign in 30/30 pairs (PP) | §7.1 |
| Same contrast, E3 randomized | PP -34.8 % [-34.9, -34.7], TG +7.1 % [+7.0, +7.2] | §7.2 |
| Pinning on the 4 physical cores vs. unpinned (E3) | PP 0x0F +0.2 %, 0-3 +0.2 %; TG 0x0F +0.1 %, 0-3 +0.1 % | §7.2 |
| 8 threads with 1 / 2 competing processes (E4) | TG slowdown 5.3× / 14.8×; PP change -47 % / -58 % | §8.1 |
| One competing process, TG: 4 threads / 7 threads (E5) | -10.5 % / -4.3 % (7 threads + 1 process vs. quiet 4 threads: -1.2 %) | §8.3 |
| One competing process, PP: 4 threads / 7 threads (E5) | -52.8 % / -26.1 % | §8.3 |
| Same configuration, different quiet sessions | largest PP spread 24.6 % (1B Q8_0, 4 threads, strict mask 0x0F (4 physical cores)) | §9 |
<!-- KEY_RESULTS:END -->

All values are computed from the raw CSVs by `scripts/analysis/make_report.py`; see `docs/RESULTS.md` for CIs, tests and caveats.

## Study machine

- CPU: Intel Core i7-10510U, 4 physical cores / 8 logical CPUs (CPU i and i+4 are SMT siblings)
- Memory: 16 GiB LPDDR3-2133, dual-channel (peak about 34.1 GB/s)
- OS: Void Linux x86_64, kernel 6.18.64_1; no swap
- Governor `powersave` (intel_pstate), turbo enabled (`no_turbo=0`), RAPL PL1 = PL2 = 51 W
- llama.cpp build 12786, commit `fd4b137e3` (CPU backend); model SHA-256 digests in `metadata/model_hashes.txt`
- Still not recorded: BIOS/microcode versions, compiler flags, AC state for early sessions (`metadata/metadata_gaps.md`)

## Experimental inventory

| Dataset | Design | Invocations |
|---|---|---:|
| A-clean | 4 model/quantization variants × threads 1, 2, 4, 8 × 20 | 320 |
| E1-tail | 2 1B quantizations × threads 6, 7, 8 × 50 | 300 |
| Stability clean / noisy | 1B Q4_K_M, 4 threads, 20 each (separate sessions; exploratory) | 20 + 20 |
| E2 affinity | 1B Q8_0, 4 threads, masks 0x0F vs 0x33, 30 randomized pairs | 60 |
| E3 pinning | 1B Q8_0, 4 threads, none / 0x0F / 0x33 / taskset 0-3 × 30 | 120 |
| E4 background load | 1B Q4_K_M, 8 threads, 0/1/2 `yes` processes × 30 | 90 |
| E5 headroom | 1B Q4_K_M, 4 threads × 0/1/2 and 7 threads × 0/1 `yes` × 20 | 100 |
| Pilot | exploratory harness check | 12 |

Each invocation produces a PP and a TG row. The pilot is excluded from inferential analyses.

## Reproduce the audit, statistics, and figures

Python 3.10+ is recommended. Install dependencies:

```sh
python3 -m pip install -r requirements.txt
```

From the repository root:

```sh
python3 scripts/analysis/audit_and_plot.py   # validation CSVs and figures
python3 scripts/analysis/make_report.py      # docs/RESULTS.md, analysis/report_tables/, README key results (~6 s)
```

The script writes validation and statistical CSVs to `analysis/`, overview plots to `figures/overview/`, and E2 figures/notes to `figures/E2/`. Figures use a white background and black/gray marks; PNG files are 320 dpi and SVG files are vector exports.

## Preliminary findings and interpretation limits

- The A-clean and E1-tail datasets contain 44 model/thread/metric groups. Repetition counts for a 5 % / 2 % relative 95 % CI half-width are variance-based planning estimates, not universal rules. The largest estimate (48 for ±2 %) comes from groups whose spread is caused by a few early invocations that began with background CPU activity; without the first three invocations the maximum is 14 (RESULTS §5.1).
- Competing load (E4, E5) and SMT placement (E2, E3) change throughput by far more than run-to-run noise on a quiet machine; the same configuration measured in different quiet sessions can differ by tens of percent (RESULTS §9). Mechanisms are hypotheses.
- In E2, 2 cores with SMT (`0x33`) show a median paired change of -24.88% in prompt processing and +7.01% in generation relative to 4 physical cores (`0x0F`), on the tested machine and workload. Both effects have the same direction in all 30 pairs.
- The E2 CSV's first physical-core invocation starts at 59°C, unlike the earlier note that all pre-run temperatures were 47–49°C. E2 does not record CPU-frequency or PL1-event telemetry; therefore, PL1 is a possible explanation for the first-invocation transient, not a mechanism proven by this CSV.
- The clean/noisy stability measurements come from separate sessions, are not randomized or paired, and have different absolute throughput levels. They are descriptive only and do not isolate a causal Firefox effect.
- A generation-throughput gain does not by itself prove a memory-bound workload.
- Results are from one laptop and should not be generalized to all CPUs, models, quantizations, or inference workloads.

See [`analysis/data_audit_report.md`](analysis/data_audit_report.md) for detailed validation, summary tables, caveats, and remaining metadata requirements.

## Data and model files

Raw CSV files are in `data/raw/`; see [`data/README.md`](data/README.md) for a data dictionary. Do **not** commit GGUF model weights, compiled binaries, or the `llama.cpp` build tree. Add official model source URLs, licenses, and SHA-256 hashes to `metadata/model_manifest.csv` when those details are recovered.

## License

- Source code and analysis scripts: MIT License (see [`LICENSE`](LICENSE)).
- Research data: CC BY 4.0 (see [`data/LICENSE`](data/LICENSE)).
- Third-party model weights and upstream software remain under their own licenses; they are not relicensed by this repository.

## Citation

A persistent DOI should be added after the first versioned release is archived with Zenodo. Until then, cite the repository URL and exact commit or release tag used.
