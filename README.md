# rsearch

Research replication package for the study provisionally titled:

> **How many runs does a tokens-per-second claim need? Measurement variability and operating-system ceilings in CPU benchmarks of quantized LLM inference.**

This repository contains benchmark data, analysis scripts, figures, and manuscript material for an empirical study of CPU-based quantized LLM inference with `llama.cpp` on a Linux laptop.

## Repository status

This is an actively developed research artifact. The E2 CPU-affinity dataset and its reproducible figures are included. The other raw experimental datasets (A-clean, E1-tail, and noisy/clean stability) should be added from the original experiment machine before treating this repository as the complete replication package.

## Study machine

Known configuration from the experiment notes:

- CPU: Intel Core i7-10510U, 4 physical cores / 8 logical CPUs
- Memory: 16 GiB LPDDR3-2133, dual-channel
- OS: Void Linux, x86_64
- CPU governor in E2: `powersave`
- Intel turbo setting in E2: enabled (`no_turbo=0`)
- Benchmark: `llama-bench` from `llama.cpp`

Exact kernel, compiler, build flags, `llama.cpp` commit, and model hashes must be recorded in `metadata/` before publication. See `metadata/system_info.md`.

## Current experimental inventory

| Experiment | Design | Status in project notes |
|---|---|---|
| A-clean | 4 GGUF model/quantization variants × threads 1, 2, 4, 8 × 20 repetitions = 320 invocations | Completed; raw CSV not yet bundled here |
| E1-tail | 2 1B quantizations × threads 6, 7, 8 × 50 repetitions = 300 invocations | Completed; raw CSV not yet bundled here |
| Noisy vs clean | 1B Q4_K_M, 4 threads, 20 repetitions per condition | Completed; raw CSVs not yet bundled here |
| E2 affinity | 30 randomized pairs; 60 invocations; 120 PP/TG observations | Raw CSV included |

Do not treat this status table as a substitute for the raw datasets. Add and validate the original CSVs before submission.

## E2 quick result

E2 compares two CPU placements on the tested i7-10510U system:

- `0x0F`: one logical CPU on each of four physical cores
- `0x33`: two physical cores with both SMT siblings
- `-t 4`, prompt length 512, generation length 128, 30 paired repetitions

| Metric | 4 physical cores | 2 cores + SMT | Median paired effect (SMT vs physical) |
|---|---:|---:|---:|
| Prompt processing | 54.15 tok/s | 40.70 tok/s | -24.88% |
| Generation | 13.46 tok/s | 14.41 tok/s | +7.01% |

The 95% percentile-bootstrap intervals for the median paired percentage effect are -24.94% to -24.66% (prompt processing) and +6.94% to +7.05% (generation). The effect direction was consistent in all 30 pairs for both metrics.

**Interpretation limits:** E2 is one CPU, one model/quantization, one set of prompt/generation lengths, and one thread count. It does not establish a universal SMT effect. The CSV contains temperatures but not CPU-frequency, package-power, RAPL-energy, PL1/PL2 limit, or throttling-flag telemetry. Therefore the first-invocation transient is observable, but attributing it specifically to PL1 requires separate supporting telemetry. Likewise, a generation gain does not by itself prove a memory-bound workload.

See [`figures/E2/E2_readme.md`](figures/E2/E2_readme.md) and [`data/raw/E2_affinity.csv`](data/raw/E2_affinity.csv).

## Reproduce E2 figures and statistics

Python 3.10+ is recommended. Install dependencies:

```sh
python3 -m pip install -r requirements.txt
```

Regenerate the plots and numeric summary:

```sh
python3 scripts/e2/plot_affinity.py
```

Outputs are written to `figures/E2/` as PNG (320 DPI) and SVG.

## Data and model files

Raw benchmark CSV files belong in `data/raw/`. Do **not** commit downloaded GGUF model weights, compiled binaries, or the `llama.cpp` build tree. Record the exact model filenames, upstream source URLs, license information, and SHA-256 hashes in `metadata/model_manifest.csv`. A reader should obtain model files from their official source under the applicable model license.

Before publication, include:

- `A_clean.csv`
- `E1_tail.csv`
- `stability_noisy_firefox_1b_q4_t4.csv`
- `stability_clean_1b_q4_t4.csv`
- `E2_affinity.csv`
- all analysis scripts and final figures
- system/build metadata and exact commands

## Data provenance

The committed E2 CSV was reconstructed from the complete terminal capture supplied for this project, which displayed the contents of `results/E2_affinity.csv`. It contains 120 data observations, 30 pair IDs, and 60 invocation orders. Replace it with the original local CSV from the experiment machine when adding the full dataset, and verify that the rows match.

## License

- Source code and analysis scripts: BSD 2-Clause License (see [`LICENSE`](LICENSE)).
- Research data: Creative Commons Attribution 4.0 International (see [`data/LICENSE`](data/LICENSE)).
- Third-party model weights and upstream software remain under their own licenses; they are not relicensed by this repository.

## Citation

A persistent DOI will be added after the first public release is archived with Zenodo. Until then, cite the repository URL and the exact Git commit or release tag used.
