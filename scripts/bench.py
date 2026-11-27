#!/usr/bin/env python3
"""Randomized repeated llama-bench runs with system telemetry -> CSV.

Each (model, threads, rep) triple is one invocation of llama-bench with -r 1,
and the whole list is shuffled so thermal drift is not confounded with config.
"""
import argparse, csv, glob, itertools, json, os, random, subprocess, threading, time


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def pkg_temp_c():
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        if read(z + "/type") == "x86_pkg_temp":
            v = read(z + "/temp")
            return int(v) / 1000 if v else ""
    return ""


def mean_freq_mhz():
    vals = [int(read(p)) for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq") if read(p)]
    return round(sum(vals) / len(vals) / 1000, 1) if vals else ""


def cpu_freqs_mhz():
    return [int(read(p)) / 1000 for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq") if read(p)]


class Sampler(threading.Thread):
    """Samples mean CPU frequency and package temperature while a run is in progress."""

    def __init__(self, dt=0.5, k=4):
        super().__init__(daemon=True)
        self.dt, self.k, self.ev, self.f, self.t, self.top = dt, k, threading.Event(), [], [], []

    def run(self):
        while not self.ev.is_set():
            fr = sorted(cpu_freqs_mhz(), reverse=True)
            if fr:
                self.f.append(sum(fr) / len(fr))
                self.top.append(sum(fr[:self.k]) / min(self.k, len(fr)))
            t = pkg_temp_c()
            if t != "":
                self.t.append(t)
            self.ev.wait(self.dt)

    def stop(self):
        self.ev.set()
        self.join()

    def summary(self):
        mean_f = round(sum(self.f) / len(self.f), 1) if self.f else ""
        top = round(sum(self.top) / len(self.top), 1) if self.top else ""
        return mean_f, (min(self.f) if self.f else ""), (max(self.t) if self.t else ""), top


def cpu_busy_pct(dt=1.0):
    def snap():
        v = [int(x) for x in read("/proc/stat").splitlines()[0].split()[1:]]
        return sum(v), v[3] + v[4]
    t0, i0 = snap()
    time.sleep(dt)
    t1, i1 = snap()
    return round(100 * (1 - (i1 - i0) / max(t1 - t0, 1)), 1)


def rapl_limits_uw():
    base = "/sys/devices/virtual/powercap/intel-rapl/intel-rapl:0/"
    return read(base + "constraint_0_power_limit_uw"), read(base + "constraint_1_power_limit_uw")


def parse_objects(text):
    """Extract every JSON object from text, even if an object spans several lines."""
    dec = json.JSONDecoder()
    i, out = 0, []
    while True:
        i = text.find("{", i)
        if i < 0:
            return out
        try:
            obj, j = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        out.append(obj)
        i = j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--threads", nargs="+", type=int, default=[4])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--p", type=int, default=512, help="prompt tokens")
    ap.add_argument("--n", type=int, default=128, help="generated tokens")
    ap.add_argument("--cooldown", type=float, default=20, help="seconds between runs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs.csv")
    ap.add_argument("--label", default="baseline", help="condition label, e.g. baseline / noturbo / perf-gov")
    a = ap.parse_args()

    plan = [(m, t, r) for m in a.models for t in a.threads for r in range(a.reps)]
    random.Random(a.seed).shuffle(plan)

    fields = ["ts", "label", "order", "model", "threads", "rep", "test", "n_tokens", "tok_s",
              "temp_before_c", "temp_after_c", "max_temp_during_c", "loadavg_before", "bg_cpu_busy_pct",
              "mean_mhz_during", "min_mhz_during", "mean_top_t_mhz", "governor", "no_turbo",
              "rapl_pl1_uw", "rapl_pl2_uw"]
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for i, (m, t, r) in enumerate(plan, 1):
            bg = cpu_busy_pct()
            tb = pkg_temp_c()
            la = read("/proc/loadavg").split()[0]
            cmd = [a.bin, "-m", m, "-t", str(t), "-p", str(a.p), "-n", str(a.n), "-r", "1", "-o", "jsonl"]
            smp = Sampler(k=t)
            smp.start()
            res = subprocess.run(cmd, capture_output=True, text=True)
            smp.stop()
            mf, mnf, mxt, tp = smp.summary()
            ta = pkg_temp_c()
            pl1, pl2 = rapl_limits_uw()
            if res.returncode != 0:
                print(f"[{i}/{len(plan)}] FAILED: {res.stderr[-200:]}")
                continue
            for d in parse_objects(res.stdout):
                is_pp = d.get("n_gen", 0) == 0
                w.writerow({
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": a.label, "order": i,
                    "model": os.path.basename(m), "threads": t, "rep": r,
                    "test": "pp" if is_pp else "tg",
                    "n_tokens": d.get("n_prompt") if is_pp else d.get("n_gen"),
                    "tok_s": d.get("avg_ts"),
                    "temp_before_c": tb, "temp_after_c": ta, "max_temp_during_c": mxt,
                    "loadavg_before": la, "bg_cpu_busy_pct": bg, "mean_mhz_during": mf, "min_mhz_during": mnf, "mean_top_t_mhz": tp,
                    "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                    "no_turbo": read("/sys/devices/system/cpu/intel_pstate/no_turbo"),
                    "rapl_pl1_uw": pl1, "rapl_pl2_uw": pl2,
                })
            f.flush()
            print(f"[{i}/{len(plan)}] {os.path.basename(m)} t={t} rep={r} temp {tb}->{ta}C")
            time.sleep(a.cooldown)


if __name__ == "__main__":
    main()
