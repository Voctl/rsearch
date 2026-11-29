# Metadata status

Recorded: CPU model/topology, RAM type, Void Linux kernel 6.18.64_1, governor/turbo (per row), RAPL limits (A-clean, E1, stability), llama.cpp build 12786 / commit fd4b137e3, SHA-256 of the four GGUF models, AC connected for E3/E4 (`logs/session_E3E4_env.txt`).

Still missing (use `not recorded`; do not infer):

- BIOS/UEFI version and microcode revision (`lscpu` reports old-microcode vulnerabilities).
- Compiler version and build flags of the llama.cpp binary.
- Confirmation that the binary was not rebuilt after 2026-11-26 17:19 (check file mtime).
- AC/battery state for pilot, stability, A-clean, E1, E2, E5.
- Official source URLs and licenses for each GGUF (`metadata/model_manifest.csv`).
- Original commands/background processes for the noisy (Firefox) session.
- Frequency/power/throttle telemetry for E2 (needed before asserting a PL1 mechanism).
