# E2 — CPU placement / SMT experiment

**Model:** Llama-3.2-1B-Instruct-Q8_0.gguf
**Binary:** llama.cpp build 12786 (`fd4b137e3`), CPU backend
**Machine:** Intel Core i7-10510U (4C/8T, 1 socket), 15.8 GiB RAM
**Config:** 4 threads, `-p 512 -n 128 -r 1 -o jsonl`, `--cpu-strict 1`
**Governor:** `powersave`, `no_turbo=0`, `energy_performance_preference=balance_performance`
**Power:** AC online, RAPL PL1 = PL2 = 51 W
**Design:** 30 paired repetitions, order randomized within each pair, 20 s cooldown
**Run:** 2026-11-27 22:01 → 22:48 (47 min), 60 invocations, 120 measurements
**Data:** `results/E2_affinity.csv` · analysis log: `logs/E2_analysis.txt`

## Topology verified from sysfs

| mask | CPUs | physical cores | SMT siblings |
|------|------|----------------|--------------|
| `0x0F` | 0,1,2,3 | core_id 0,1,2,3 (4 distinct cores) | none |
| `0x33` | 0,1,4,5 | core_id 0,1 (2 distinct cores) | yes, both threads per core |

So `0x0F` = 4 threads on 4 physical cores; `0x33` = 4 threads on 2 physical cores
using both SMT siblings. Thread count is identical (4) in both conditions, which is
what makes the comparison clean.

## Descriptive statistics (tok/s)

| placement | test | n | median | mean | sd | CV% | min | max | 95% CI of median |
|---|---|---|---|---|---|---|---|---|---|
| physical_4cores | pp | 30 | 54.15 | 54.94 | 4.65 | 8.46 | 53.21 | 79.51 | [54.02, 54.27] |
| physical_4cores | tg | 30 | 13.46 | 13.46 | 0.07 | 0.53 | 13.12 | 13.52 | [13.45, 13.49] |
| smt_2cores | pp | 30 | 40.70 | 40.70 | 0.09 | 0.23 | 40.41 | 40.86 | [40.68, 40.76] |
| smt_2cores | tg | 30 | 14.41 | 14.41 | 0.02 | 0.16 | 14.33 | 14.46 | [14.40, 14.41] |

Excluding rep 1 (see outlier note): physical pp sd = 0.29 (CV 0.54 %), smt pp sd = 0.09.
Within-session noise is therefore **<1 %**, i.e. the effect sizes below are ~10–100×
larger than the measurement noise.

## Paired comparison (smt_2cores vs physical_4cores)

| test | median phys | median smt | median paired change | 95 % CI | ratio | faster/slower | Wilcoxon | sign test |
|---|---|---|---|---|---|---|---|---|
| pp | 54.15 | 40.70 | **−24.88 %** | [−24.94, −24.66] | 0.751x | 0/30 faster, 30/30 slower | p < 0.0001 | p < 0.0001 |
| tg | 13.46 | 14.41 | **+7.01 %** | [+6.94, +7.05] | 1.070x | 30/30 faster | p < 0.0001 | p < 0.0001 |

Direction is unanimous: **every** one of the 30 pairs moves the same way for both
metrics. Per-rep PP change ranges −23.6 … −25.4 % (excluding rep 1), TG +6.65 … +7.54 %.

## Main result

At a fixed 4-thread configuration on a 4C/8T mobile CPU:

* **Prompt processing loses ~25 %** when the 4 threads are packed onto 2 physical
  cores with SMT (`0x33`) instead of spread over 4 physical cores (`0x0F`).
  PP is compute/FMA-bound. Per physical core: 54.15/4 = 13.54 tok/s with one thread,
  40.70/2 = 20.35 tok/s with two SMT threads → SMT adds **+50 %** throughput per core
  (1.50×, nowhere near 2×). Two such cores ≈ 3.0 core-equivalents, hence 3.0/4 = 0.75×.
* **Token generation gains ~7 %** on the SMT placement. TG is memory-bandwidth/latency
  bound; 4 threads on 2 cores keep the working set in 2 private L2 caches and reduce
  cross-core cache traffic, which slightly beats the 4-core spread.

So the answer to "does SMT help LLM inference?" is **workload-dependent**: it hurts
prefill and helps decode, on this machine by a factor of ~3.5 in magnitude.

## Outlier / turbo-burst note (important)

Rep 1 (physical, first invocation of the session) measured PP = **79.51 tok/s**, i.e.
+47 % above the 54.15 tok/s steady state. All later physical runs sit at 53.2–54.3.
The pattern is consistent with a **fresh PL1 power budget**: the first burst boosts to
~4.9 GHz, then the 51 W sustained limit settles the package at a flat 3.3 GHz for the
rest of the run (PL1 sliding window is longer than the 20 s cooldown).

Consequences:

1. The median/paired statistics are unaffected (median is robust, and the ratio is
   identical with or without rep 1: 0.7512 vs 0.7516).
2. The earlier single-shot pilot (94.63 vs 44.28 → −53 %) was almost certainly taken
   during that first turbo burst for the physical condition and after power-budget
   saturation for the SMT condition. **The −53 % figure is an order/thermal artifact,
   not a topology effect.** The randomized paired design is what removed it — this is
   exactly the confound the 30×2 design was meant to catch.
3. Absolute values from this session must not be compared with earlier sessions that
   ran at different clocks.

## Drift & thermal sanity

* r(rep, tok/s): pp −0.30 (phys) / −0.41 (smt), tg ≈ 0.00 → no meaningful drift;
  first-half vs second-half medians differ by <0.3 %.
* Package temperature stayed at 47–49 °C before each run, 57–59 °C after → no thermal
  throttling region; the clock limit is the power budget, not temperature.
* `loadavg_before` 0.7 → 2.4 over the session is the benchmark's own decaying 1-min
  load average, not external interference (no browser, no other heavy jobs).

## Threats to validity / next steps

1. **Clock not pinned.** Both conditions happened to run at 3.3 GHz, which is what makes
   the comparison fair, but this was emergent, not enforced. Re-running with
   `scaling_max_freq=3300000` (or `cpupower frequency-set -u 3.3GHz`) would make it
   explicit and remove the rep-1 burst entirely.
2. **Single model / single prompt length.** 1B Q8_0, 512-token prompt. PP penalty should
   shrink for larger batches that are bandwidth-bound; check 3B Q8_0 and `-p 128/2048`.
3. **Single machine.** i7-10510U has 8 MiB shared L3 and 2 threads/core; a desktop with
   larger L3 and no 51 W cap may show a different TG crossover.
4. **TG +7 % is small but extremely consistent.** Replicate on a second day to rule out
   any session-specific state.
