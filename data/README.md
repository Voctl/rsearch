# Raw data dictionary

All CSV files contain raw benchmark outputs. Each benchmark invocation is represented by two rows: `pp` (prompt processing) and `tg` (token generation). `tok_s` is throughput in tokens per second.

| File | Content | Sampling design | Analysis role |
|---|---|---|---|
| `A_clean.csv` | 4 Llama 3.2 model/quantization variants, threads 1/2/4/8 | 20 repetitions per model × thread; 320 invocations | Primary baseline/thread-scaling and variability analysis |
| `E1_tail.csv` | 1B Q4_K_M and Q8_0, threads 6/7/8 | 50 repetitions per model × thread; 300 invocations | Primary high-thread-count tail/variability analysis |
| `stability_clean_1b_q4_t4.csv` | 1B Q4_K_M, 4 threads, clean session | 20 invocations | Exploratory clean-session distribution |
| `stability_noisy_firefox_1b_q4_t4.csv` | 1B Q4_K_M, 4 threads, noisy/Firefox session | 20 invocations | Exploratory session contrast; not a randomized paired effect |
| `E2_affinity.csv` | 1B Q8_0, 4 threads, 0x0F vs 0x33 CPU masks | 30 randomized pairs; 60 invocations | Paired CPU-placement/SMT analysis |
| `E3_pinning.csv` | 1B Q8_0, 4 threads, placements `none` / `0x0F` / `0x33` / `0-3` | 30 randomized repetitions per placement; 120 invocations | Primary CPU-placement/pinning and SMT analysis |
| `E4_bgload.csv` | 1B Q4_K_M, 8 threads, 0/1/2 `yes` busy-loop processes | 30 randomized repetitions per condition; 90 invocations | Background-load / oversubscription sensitivity analysis |
| `E5_headroom.csv` | 1B Q4_K_M; 4 threads with 0/1/2 and 7 threads with 0/1 `yes` busy-loop processes | 20 randomized repetitions per condition; 100 invocations | Headroom analysis: does leaving one logical CPU free offset a competing process |
| `pilot.csv` | Early 1B/3B Q4 pilot observations | 2 repetitions per configuration | Exploratory only; excluded from primary inferential summaries |

## Important field differences

- `mean_mhz_during` is sampled while the benchmark runs; `mean_mhz_before` is sampled before launching it. These fields are not interchangeable.
- `bg_cpu_busy_pct` (E3/E4) is sampled in the 1 s window *before* the load generators are started. It documents that the machine was idle at run start; it does **not** measure the induced background load.
- `mean_mhz_during` (E3/E4) averages all 8 logical CPUs, so idle cores pull it down; `active_mhz` averages only the pinned/allowed CPUs (or the k fastest CPUs when unpinned) and is the field to use for per-run clock comparisons.
- `cpuset` (E3/E4): `0x0F` / `0x33` = llama-bench native `--cpu-mask` with `--cpu-strict 1`; `0-3` = `taskset -c` only (threads may migrate inside the set); `none` = unpinned.
- The noisy stability CSV has no `loadavg_before` or `bg_cpu_busy_pct` fields.
- E2 has temperature, governor and `no_turbo` fields, but no CPU frequency, RAPL power/energy, PL1/PL2 limit-event, or throttling-counter telemetry.
- E3/E4 add per-run frequency (`mean_mhz_during`, `min_mhz_during`, `active_mhz`), peak temperature (`max_temp_during_c`), `idle_wait_s`, `cpuset` and `bg_procs`; they have no RAPL power/energy or throttling-counter telemetry either.
- Empty/absent optional telemetry fields should not be interpreted as zero.

Do not merge absolute throughput values across separate sessions without modeling session/power-state differences. Keep all raw rows and document any exclusion rule before applying it.
