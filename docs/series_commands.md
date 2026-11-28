# Exact benchmark commands per series

All series ran on the same machine (see `metadata/`) with llama.cpp build 12786
(commit `fd4b137e3`, as reported by `llama-bench`; see `metadata/llama_cpp_commit.txt`),
launched from `emse-bench/`, governor `powersave`, turbo enabled (`no_turbo=0`, recorded per
row in the CSVs). Firefox and other desktop applications were closed, except in the noisy
stability series. E3 and E4 ran with the AC adapter connected (`logs/session_E3E4_env.txt`).
The order within a series is a seeded shuffle of the (model, threads, repetition) list;
`--seed` was left at the script default (42) unless stated.

Scripts: `scripts/benchmark/bench.py` (pilot, stability, A-clean, E1; telemetry columns grew
between versions), `scripts/benchmark/bench_v5.py` (E3-E5), `scripts/e2/` (E2).

pilot

    python3 bench.py --bin llama.cpp/build/bin/llama-bench \
      --models models/Llama-3.2-1B-Instruct-Q4_K_M.gguf models/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
      --threads 1 4 8 --reps 2 --cooldown 5 --label pilot --out results/pilot.csv

stability, clean (the noisy series used the same arguments with Firefox open,
`--label stability`, and was renamed afterwards)

    python3 bench.py --bin llama.cpp/build/bin/llama-bench \
      --models models/Llama-3.2-1B-Instruct-Q4_K_M.gguf --threads 4 --reps 20 --cooldown 20 \
      --label stability-clean --out results/stability_clean_1b_q4_t4.csv

A-clean

    python3 bench.py --bin llama.cpp/build/bin/llama-bench \
      --models models/Llama-3.2-1B-Instruct-Q4_K_M.gguf models/Llama-3.2-1B-Instruct-Q8_0.gguf \
               models/Llama-3.2-3B-Instruct-Q4_K_M.gguf models/Llama-3.2-3B-Instruct-Q8_0.gguf \
      --threads 1 2 4 8 --reps 20 --cooldown 20 --label A-clean --out results/A_clean.csv

E1 (tail)

    python3 bench.py --bin llama.cpp/build/bin/llama-bench \
      --models models/Llama-3.2-1B-Instruct-Q4_K_M.gguf models/Llama-3.2-1B-Instruct-Q8_0.gguf \
      --threads 6 7 8 --reps 50 --cooldown 20 --seed 7 --label E1-tail --out results/E1_tail.csv

E3 (pinning)

    python3 bench_v5.py --bin llama.cpp/build/bin/llama-bench \
      --models models/Llama-3.2-1B-Instruct-Q8_0.gguf --configs 4:none 4:0x0F 4:0x33 4:0-3 \
      --reps 30 --cooldown 20 --warmup 2 --seed 11 --label E3-pinning --out results/E3_pinning.csv

E4 (background load, 8 threads)

    python3 bench_v5.py --bin llama.cpp/build/bin/llama-bench \
      --models models/Llama-3.2-1B-Instruct-Q4_K_M.gguf --configs 8:none:0 8:none:1 8:none:2 \
      --reps 30 --cooldown 20 --warmup 2 --seed 12 --label E4-bgload --out results/E4_bgload.csv

E5 (headroom)

    python3 -u bench_v5.py --bin llama.cpp/build/bin/llama-bench \
      --models models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
      --configs 4:none:0 4:none:1 4:none:2 7:none:0 7:none:1 \
      --reps 20 --cooldown 20 --warmup 2 --seed 13 --label E5-headroom --out results/E5_headroom.csv
