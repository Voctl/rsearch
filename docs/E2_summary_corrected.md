# E2: CPU placement and SMT experiment (corrected summary)

This note is based on the original local file `data/raw/E2_affinity.csv`, not the earlier terminal-capture reconstruction.

## Design

- Model: `Llama-3.2-1B-Instruct-Q8_0.gguf`
- Benchmark: CPU-only `llama-bench`
- Machine: Intel Core i7-10510U, 4 physical cores / 8 logical CPUs, 16 GiB RAM
- Conditions: four threads on four distinct cores (`0x0F`) versus four threads on two cores using both SMT siblings (`0x33`)
- Both conditions used 512 prompt tokens, 128 generated tokens, `-r 1`, JSONL output, and `--cpu-strict 1`
- Design: 30 randomized pairs, 60 invocations, 120 PP/TG rows
- Governor recorded: `powersave`; turbo enabled (`no_turbo=0`)
- Session notes identify llama.cpp build 12786, commit `fd4b137e3`

The CSV confirms 30 complete pairs, 19 physical-first and 11 SMT-first pairs, four threads in all rows, and the expected CPU mask for each placement.

## Results

| Metric | Four physical cores median | Two cores + SMT median | Median paired effect | 95% bootstrap CI |
|---|---:|---:|---:|---:|
| Prompt processing | 54.15 tok/s | 40.70 tok/s | -24.88% | [-24.94%, -24.66%] |
| Token generation | 13.46 tok/s | 14.41 tok/s | +7.01% | [+6.94%, +7.05%] |

All 30 paired effects have the same direction for each metric. Exact two-sided Wilcoxon signed-rank and sign tests give p = 1.86 × 10^-9 for both metrics. The first pair is retained. Excluding it changes the median paired effect from -24.88% to -24.87% for PP and leaves the TG estimate at +7.01% after rounding.

## Corrected temperature statement

The first physical-core invocation starts at 59°C and ends at 58°C. Across all E2 rows, pre-run temperatures range from 47°C to 59°C and post-run temperatures from 57°C to 59°C. The earlier statement that every run started at 47–49°C is inconsistent with the original CSV and must not be repeated.

## Interpretation limits

1. The first physical-core PP result is 79.508 tok/s, well above the other physical-core PP observations. The paired median effect is robust to retaining this pair, but the CSV does not identify the mechanism behind the transient.
2. E2 does not record CPU-frequency samples, package-power/RAPL energy, PL1/PL2 limit-event flags, or throttle counters. A PL1 power-budget explanation is plausible from session notes but is **not established by the E2 CSV**. Do not state it as a demonstrated cause.
3. The generation advantage does not establish memory-bandwidth-bound behavior or a cache-locality mechanism. Hardware counters or direct memory-bandwidth measurements would be needed.
4. The result applies to this CPU, model, quantization, four-thread placement, 512-token prompt, and 128-token generation workload only.

## Source log

The original supplied analysis log is preserved at `logs/E2_analysis_original.txt`. Recomputed statistics from the original CSV are in `analysis/E2_paired_reanalysis.csv`; figures are in `figures/E2/`.
