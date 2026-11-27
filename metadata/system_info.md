# Experimental system metadata

## Known facts

- CPU: Intel Core i7-10510U
- Topology: 1 socket, 4 physical cores, 2 threads per core (8 logical CPUs)
- Memory: 16 GiB LPDDR3-2133, two 8 GiB devices, dual-channel
- Operating system: Void Linux, x86_64
- E2 governor: `powersave`
- E2 turbo: enabled (`/sys/devices/system/cpu/intel_pstate/no_turbo` = `0`)

## Fill from the experiment host before submission

```text
Kernel release:
Void Linux release/date:
llama.cpp Git commit:
llama-bench version/help output:
Compiler and version:
CMake version:
Exact CMake/build flags:
Python version:
CPU microcode version:
BIOS/UEFI version:
AC adapter / power condition:
Ambient temperature (if recorded):

```

Store command outputs in this directory (for example `uname.txt`, `lscpu.txt`,
`compiler.txt`, and `llama_cpp_commit.txt`). Do not include private hostnames,
usernames, access tokens, or unrelated personal information.
