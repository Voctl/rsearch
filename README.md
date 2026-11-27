# rsearch

Research replication package for the study provisionally titled:

> **How Many Runs Does a Tokens-per-Second Claim Need? Measurement Variability and System-Configuration Effects in CPU Benchmarks of Quantized LLM Inference**

This repository contains raw benchmark observations, analysis code, figures, and manuscript material for CPU-based quantized LLM inference using `llama.cpp` on a Linux laptop.

## Repository status

The original A-clean, E1-tail, clean/noisy stability, E2 affinity, and pilot CSV files are now included under `data/raw/`. The original local E2 CSV has replaced the earlier terminal-capture reconstruction. `analysis/data_validation.csv` records the audit result.

## Study machine

Known system details from the experiment notes:

- CPU: Intel Core i7-10510U, 4 physical cores / 8 logical CPUs
- Memory: 16 GiB LPDDR3-2133, dual-channel
- OS: Void Linux, x86_64
- CPU governor in A-clean/E1/stability/E2 records: `powersave`
- Intel turbo setting: enabled (`no_turbo=0`)
- RAPL PL1/PL2 limits recorded in A-clean/E1/stability datasets: 51 W each
- Benchmark: `llama-bench` from `llama.cpp`

Exact kernel, firmware/microcode, compiler/build flags, and model hashes are not all present in the supplied archive. The E2 notes identify llama.cpp build 12786 and commit `fd4b137e3`; do not assume that this build identifier applies to every earlier session. Missing provenance is listed in `analysis/data_audit_report.md`.

## Experimental inventory

| Dataset | Design | Status |
|---|---|---|
| A-clean | 4 model/quantization variants × threads 1, 2, 4, 8 × 20 repetitions | Raw CSV included; 320 invocations |
| E1-tail | 2 1B quantizations × threads 6, 7, 8 × 50 repetitions | Raw CSV included; 300 invocations |
| Stability clean | 1B Q4_K_M, 4 threads, 20 repetitions | Raw CSV included; exploratory session |
| Stability noisy/Firefox | 1B Q4_K_M, 4 threads, 20 repetitions | Raw CSV included; exploratory session contrast |
| E2 affinity | 30 randomized pairs, 60 invocations, 120 PP/TG observations | Raw local CSV included and audited |
| Pilot | Early pilot observations | Raw CSV included; exploratory only |

Across the six CSVs there are 1,464 throughput observations representing 732 benchmark invocations. Each invocation produces a PP and TG row. The pilot is excluded from primary inferential analyses because it has only two repetitions per configuration.

## Reproduce the audit, statistics, and figures

Python 3.10+ is recommended. Install dependencies:

```sh
python3 -m pip install -r requirements.txt
```

From the repository root:

```sh
python3 scripts/analysis/audit_and_plot.py
```

The script writes validation and statistical CSVs to `analysis/`, overview plots to `figures/overview/`, and E2 figures/notes to `figures/E2/`. Figures use a white background and black/gray marks; PNG files are 320 dpi and SVG files are vector exports.

## Preliminary findings and interpretation limits

- The A-clean and E1-tail datasets contain 44 model/thread/metric groups. The audit estimates per-group repetition counts for relative 95% Student-t confidence-interval half-width targets of 5% and 2%. These are variance-based planning estimates, not universal run-count rules.
- In E2, 2 cores with SMT (`0x33`) show a median paired change of -24.88% in prompt processing and +7.01% in generation relative to 4 physical cores (`0x0F`), on the tested machine and workload. Both effects have the same direction in all 30 pairs.
- The E2 CSV's first physical-core invocation starts at 59°C, unlike the earlier note that all pre-run temperatures were 47–49°C. E2 does not record CPU-frequency or PL1-event telemetry; therefore, PL1 is a possible explanation for the first-invocation transient, not a mechanism proven by this CSV.
- The clean/noisy stability measurements come from separate sessions, are not randomized or paired, and have different absolute throughput levels. They are descriptive only and do not isolate a causal Firefox effect.
- A generation-throughput gain does not by itself prove a memory-bound workload.
- Results are from one laptop and should not be generalized to all CPUs, models, quantizations, or inference workloads.

See [`analysis/data_audit_report.md`](analysis/data_audit_report.md) for detailed validation, summary tables, caveats, and remaining metadata requirements.

## Data and model files

Raw CSV files are in `data/raw/`; see [`data/README.md`](data/README.md) for a data dictionary. Do **not** commit GGUF model weights, compiled binaries, or the `llama.cpp` build tree. Add official model source URLs, licenses, and SHA-256 hashes to `metadata/model_manifest.csv` when those details are recovered.

## License

- Source code and analysis scripts: BSD 2-Clause License (see [`LICENSE`](LICENSE)).
- Research data: CC BY 4.0 (see [`data/LICENSE`](data/LICENSE)).
- Third-party model weights and upstream software remain under their own licenses; they are not relicensed by this repository.

## Citation

A persistent DOI should be added after the first versioned release is archived with Zenodo. Until then, cite the repository URL and exact commit or release tag used.
