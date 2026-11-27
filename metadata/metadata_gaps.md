# Metadata gaps to resolve before submission

The supplied archive allows the following to be documented: CPU model and core topology, RAM capacity/type, Void Linux x86_64, governor and turbo state, RAPL PL1/PL2 limits in most datasets, llama-bench command parameters in scripts, and E2 llama.cpp build/commit information.

Still needed from the experiment machine or historical logs:

- Exact kernel release for each session (`uname -a` / `uname -r`).
- BIOS/UEFI version and microcode revision.
- Compiler version and build flags used for each llama.cpp binary.
- Exact llama.cpp commit/build ID for A-clean, E1-tail, and stability sessions (do not infer from E2).
- SHA-256 hashes and official source URLs/licenses for each GGUF model.
- Power source / AC state per session, and any manual CPU-frequency limits.
- Original commands and detailed background-process condition for the noisy/Firefox session.
- Separate CPU-frequency, package-power/energy, PL1/PL2 event, and throttling-counter telemetry for E2 if the PL1 mechanism is to be asserted.

Do not fabricate missing values. Use `not recorded` where the original logs cannot recover them.
