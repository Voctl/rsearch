# Raw data dictionary

All CSV files contain raw benchmark outputs. Each benchmark invocation is represented by two rows: `pp` (prompt processing) and `tg` (token generation). `tok_s` is throughput in tokens per second.

| File | Content | Sampling design | Analysis role |
|---|---|---|---|
| `A_clean.csv` | 4 Llama 3.2 model/quantization variants, threads 1/2/4/8 | 20 repetitions per model × thread; 320 invocations | Primary baseline/thread-scaling and variability analysis |
| `E1_tail.csv` | 1B Q4_K_M and Q8_0, threads 6/7/8 | 50 repetitions per model × thread; 300 invocations | Primary high-thread-count tail/variability analysis |
| `stability_clean_1b_q4_t4.csv` | 1B Q4_K_M, 4 threads, clean session | 20 invocations | Exploratory clean-session distribution |
| `stability_noisy_firefox_1b_q4_t4.csv` | 1B Q4_K_M, 4 threads, noisy/Firefox session | 20 invocations | Exploratory session contrast; not a randomized paired effect |
| `E2_affinity.csv` | 1B Q8_0, 4 threads, 0x0F vs 0x33 CPU masks | 30 randomized pairs; 60 invocations | Paired CPU-placement/SMT analysis |
| `pilot.csv` | Early 1B/3B Q4 pilot observations | 2 repetitions per configuration | Exploratory only; excluded from primary inferential summaries |

## Important field differences

- `mean_mhz_during` is sampled while the benchmark runs; `mean_mhz_before` is sampled before launching it. These fields are not interchangeable.
- The noisy stability CSV has no `loadavg_before` or `bg_cpu_busy_pct` fields.
- E2 has temperature, governor and `no_turbo` fields, but no CPU frequency, RAPL power/energy, PL1/PL2 limit-event, or throttling-counter telemetry.
- Empty/absent optional telemetry fields should not be interpreted as zero.

Do not merge absolute throughput values across separate sessions without modeling session/power-state differences. Keep all raw rows and document any exclusion rule before applying it.
