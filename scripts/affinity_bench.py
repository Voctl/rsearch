#!/usr/bin/env python3
import argparse
import csv
import datetime
import json
import os
import random
import subprocess
import time
from pathlib import Path
import glob

def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""

def temperature():
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        if read(z + "/type") == "x86_pkg_temp":
            v = read(z + "/temp")
            return int(v) / 1000 if v else ""
    return ""

def json_objects(s):
    decoder = json.JSONDecoder()
    objects = []
    i = 0
    while True:
        i = s.find("{", i)
        if i < 0:
            break
        try:
            obj, end = decoder.raw_decode(s, i)
            objects.append(obj)
            i = end
        except json.JSONDecodeError:
            i += 1
    return objects

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bin", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--cooldown", type=int, default=20)
    p.add_argument("--seed", type=int, default=2711)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.exists():
        raise SystemExit(f"Output already exists: {out}")

    conditions = [
        ("physical_4cores", "0x0F"),
        ("smt_2cores", "0x33"),
    ]

    rng = random.Random(a.seed)
    jobs = []

    # Randomize the order inside every paired repetition.
    for rep in range(1, a.reps + 1):
        pair = conditions.copy()
        rng.shuffle(pair)
        for label, mask in pair:
            jobs.append((rep, label, mask))

    fields = [
        "timestamp", "rep", "order", "placement", "cpu_mask",
        "cpu_strict", "model", "threads", "test", "n_tokens",
        "tok_s", "elapsed_s", "temp_before_c", "temp_after_c",
        "loadavg_before", "governor", "no_turbo"
    ]

    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        f.flush()

        for i, (rep, label, mask) in enumerate(jobs, 1):
            tb = temperature()
            load = read("/proc/loadavg").split()[0]

            cmd = [
                a.bin,
                "-m", a.model,
                "-t", "4",
                "-p", "512",
                "-n", "128",
                "-r", "1",
                "-o", "jsonl",
                "-C", mask,
                "--cpu-strict", "1"
            ]

            start = time.monotonic()
            result = subprocess.run(
                cmd, capture_output=True, text=True
            )
            elapsed = time.monotonic() - start
            ta = temperature()

            if result.returncode != 0:
                raise SystemExit(
                    f"FAILED at {i}/{len(jobs)}:\n{result.stderr}"
                )

            objects = json_objects(result.stdout)

            if len(objects) != 2:
                raise SystemExit(
                    f"Expected 2 JSON objects, got {len(objects)} "
                    f"at run {i}"
                )

            values = {}

            for d in objects:
                test = "pp" if d.get("n_gen", 0) == 0 else "tg"
                values[test] = d.get("avg_ts")

                writer.writerow({
                    "timestamp": datetime.datetime.now().astimezone().isoformat(),
                    "rep": rep,
                    "order": i,
                    "placement": label,
                    "cpu_mask": d.get("cpu_mask"),
                    "cpu_strict": d.get("cpu_strict"),
                    "model": os.path.basename(a.model),
                    "threads": d.get("n_threads"),
                    "test": test,
                    "n_tokens": d.get("n_prompt") or d.get("n_gen"),
                    "tok_s": d.get("avg_ts"),
                    "elapsed_s": round(elapsed, 2),
                    "temp_before_c": tb,
                    "temp_after_c": ta,
                    "loadavg_before": load,
                    "governor": read(
                        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
                    ),
                    "no_turbo": read(
                        "/sys/devices/system/cpu/intel_pstate/no_turbo"
                    ),
                })

            f.flush()

            print(
                f"[{i}/{len(jobs)}] {label} "
                f"rep={rep} PP={values.get('pp')} "
                f"TG={values.get('tg')} "
                f"time={elapsed:.1f}s",
                flush=True
            )

            if i < len(jobs):
                time.sleep(a.cooldown)

    print("EXPERIMENT COMPLETE", flush=True)

if __name__ == "__main__":
    main()
