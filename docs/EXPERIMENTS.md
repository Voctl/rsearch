# Experiment log

Chronological description of every series: question, design, exact command, what was observed in the run itself, deviations and known issues. Numbers are in [`RESULTS.md`](RESULTS.md); commands are repeated in [`series_commands.md`](series_commands.md). Times are local (UTC+04:00).

## Overview

| Series | Date | Question | Design | Invocations |
|---|---|---|---|---:|
| Pilot | 2026-11-26 17:26 | Does the harness work; what thread range matters? | 1B/3B Q4_K_M × t = 1, 4, 8 × 2 reps | 12 |
| Stability noisy | 2026-11-26 21:03 | Is a 20-run series stable at all? | 1B Q4_K_M, t = 4, Firefox open | 20 |
| Stability clean | 2026-11-26 21:22 | Same, desktop clean | same | 20 |
| A-clean | 2026-11-26 22:02 | Run-to-run variability across models and threads | 4 models × t = 1, 2, 4, 8 × 20 | 320 |
| E1-tail | 2026-11-27 05:16 | Large-thread tail (6–8 threads) with 50 reps | 2 × 1B models × t = 6, 7, 8 × 50 | 300 |
| E2 affinity | 2026-11-27 22:01 | Physical cores vs SMT siblings | 1B Q8_0, t = 4, masks 0x0F / 0x33, 30 randomized pairs | 60 |
| E3 pinning | 2026-11-28 08:53 | Is pinning itself costly? Replicate SMT contrast | 1B Q8_0, t = 4, none / 0x0F / 0x33 / taskset 0-3 × 30 | 120 |
| E4 background load | 2026-11-28 10:23 | Oversubscription at 8 threads | 1B Q4_K_M, t = 8, 0 / 1 / 2 `yes` × 30 | 90 |
| E5 headroom | 2026-11-28 19:13 | Does leaving a CPU free help under load? | 1B Q4_K_M, t = 4 × bg 0/1/2, t = 7 × bg 0/1, × 20 | 100 |

## Pilot
Purpose: check the harness (JSONL parsing, telemetry, CSV), see the thread-scaling shape. Two repetitions per configuration, 5 s cool-down. Exploratory only; not used in any inferential analysis.

## Stability series (noisy and clean)
Purpose: decide whether a 20-repetition series gives stable numbers. The first session ran with Firefox open (noted from `top`, not controlled); the second with a clean desktop. They are different sessions, not interleaved; the contrast is descriptive. The noisy series used the same script arguments and was renamed afterwards (`label: stability`). Telemetry columns differ from later series (no `loadavg_before` in the noisy file).

## A-clean
Primary dataset for the repetition-count question. 4 models (1B/3B × Q4_K_M/Q8_0) × threads 1, 2, 4, 8 × 20 repetitions = 320 invocations, seeded shuffle, 20 s cool-down, 0 failed invocations, 6.49 h. Records RAPL PL1/PL2.
Known issues: (i) the first three invocations (3B Q8_0 t=2; 1B Q8_0 t=8; 1B Q4_K_M t=8) started with pre-run background CPU activity of 3.3–4.6 % and contain low outliers; they drive the highest CVs of the series (see RESULTS §5.1). (ii) Power source (AC/battery) was not recorded. (iii) No idle gating in this version of the script.

## E1-tail
2 × 1B quantizations × t = 6, 7, 8 × 50 repetitions, seed 7, 3.26 h. Purpose: a larger sample for the thread counts near and at the logical-CPU count. Observations: no low outliers in any of 12 cells; non-monotone PP scaling (t = 7 below t = 6). One high TG observation at t = 6 (29.37 tok/s) is unexplained and retained.

## E2 affinity
Design: 30 randomized pairs; each pair runs the 4-core mask (0x0F) and the 2-core+SMT mask (0x33) in random order (19 physical-first, 11 SMT-first), both with `--cpu-strict 1`. The first physical-core PP value (79.5 tok/s) is far above the other physical runs; it is retained and the paired median is insensitive to it. No frequency or power telemetry was recorded in this series, so no mechanism is claimed. The earlier note that all runs started at 47–49 °C was wrong: pre-run temperatures span 47–59 °C.

## E3 pinning
Added after noticing that E2 had no unpinned reference. 1B Q8_0, 4 threads, four placements × 30 repetitions randomized in one sequence (seed 11), 2 warm-ups. `bench_v5.py` uses `--cpu-mask/--cpu-strict` for hex masks (same mechanism as E2) and `taskset` for the list `0-3`. Idle gating and `active_mhz`/peak temperature are recorded. AC adapter connected (`logs/session_E3E4_env.txt`). Observation: the baseline physical-core throughput in this session is higher than in E2's physical arm, so the SMT penalty in PP is larger here (see RESULTS §7.3, §9).

## E4 background load
1B Q4_K_M, 8 threads (= all logical CPUs), 0/1/2 `yes` processes, 30 repetitions each, seed 12, same session as E3 (AC connected). The competing processes start 2 s before the benchmark and are not pinned.

## E5 headroom
1B Q4_K_M; 4 threads × 0/1/2 `yes` and 7 threads × 0/1 `yes`, 20 repetitions each (100 invocations), seed 13, `python3 -u` for unbuffered progress output. Run in a later session (19:13). No 8-thread arm in this session; E4 is a separate session.

**Annotation (order 1).** Invocation 1 (t = 4, bg = 1) waited 62.1 s in the idle gate because other operations (git, `sha256sum`) were running on the machine during the series start; its PP value is 96.2 tok/s and TG 19.1 tok/s. It is retained. Operating rule going forward: no other work on the benchmark machine during a series. The row is documented in `data/raw/README.md`; RESULTS §5.3 reports the group with and without it.

## Deviations and caveats summary
- Script versions differ across series (telemetry columns grew); the benchmark command line is the same for PP/TG parameters throughout.
- Binary: build 12786 / commit `fd4b137e3` recorded for E2; the same binary is believed to have been used for all series (no rebuild after 2026-11-26 17:19 — to be confirmed by the file's modification time).
- AC adapter state is unknown for pilot, stability, A-clean, E1, E2.
- BIOS/microcode versions and compiler flags are not recorded; `lscpu` reports old microcode vulnerabilities (`Vulnerable: No microcode`).
- Possible follow-up (E6): pin the competing process to an SMT sibling of a worker CPU versus a non-sibling CPU, to test the sibling-sharing explanation for the large PP loss under load; and an 8-thread arm in the E5 session.
