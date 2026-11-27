# Environment manifest template

Complete one copy per benchmark session where possible. Do not infer missing historical values. Use `not recorded` when logs cannot recover them.

| Field | Recorded value | Source / evidence |
|---|---|---|
| Session label |  |  |
| Date/time and timezone |  |  |
| CPU model | Intel Core i7-10510U | Experiment notes |
| Physical/logical cores | 4 / 8 | `lscpu` output to archive |
| RAM | 16 GiB LPDDR3-2133 dual-channel | Experiment notes |
| OS distribution | Void Linux x86_64 | Experiment notes |
| Kernel release | NOT_RECORDED | `uname -a` / historical log |
| BIOS/UEFI version | NOT_RECORDED | `dmidecode` / firmware record |
| Microcode revision | NOT_RECORDED | `/proc/cpuinfo` |
| Compiler and version | NOT_RECORDED | build log |
| llama.cpp commit/build | NOT_RECORDED except E2 notes: build 12786, `fd4b137e3` | build log / notes |
| Compiler/build flags | NOT_RECORDED | CMake/build log |
| CPU governor | `powersave` in CSV records | raw CSV |
| Turbo setting | enabled (`no_turbo=0`) in CSV records | raw CSV |
| RAPL PL1/PL2 | 51 W in A-clean/E1 records | raw CSV |
| AC/battery state | NOT_RECORDED except E2 notes report AC online | session log |
| CPU affinity | per dataset / run | raw CSV / command line |
| Model file hashes | NOT_RECORDED | SHA-256 model files |
| Background load | recorded fields differ by dataset | raw CSV |
| Benchmark command | see checked-in scripts; recover exact invocation | shell history / run log |
| RNG seed / ordering | exact historical seed NOT_RECORDED unless recovered | run script / shell history |

## Required practice for future runs

Save this manifest next to every dataset. Also save the exact command line, `git rev-parse HEAD` for llama.cpp, compiler/build configuration, hashes of model files, `uname -a`, `lscpu`, governor/turbo/power-limit state, and the run-order random seed.
