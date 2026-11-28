#!/usr/bin/env python3
"""Randomized repeated llama-bench runs with telemetry -> CSV (v5).

New in v5:
  --configs T:CPUSET[:BG]   threads + placement (none | 0xMASK strict | taskset list) + N 'yes' load processes
  --warmup N           throwaway invocations per model before the series (warms page cache)
  --idle-max/--idle-timeout   wait until system CPU busy% is low before each run
"""
import argparse, csv, glob, json, os, random, re, shutil, subprocess, sys, threading, time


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


def cpu_freqs():
    out = {}
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
        v = read(p)
        m = re.search(r"/cpu(\d+)/cpufreq", p)
        if v and m:
            out[int(m.group(1))] = int(v) / 1000
    return out


def parse_cpus(s):
    if s.lower().startswith("0x"):
        mask = int(s, 16)
        return [i for i in range(64) if (mask >> i) & 1]
    out = []
    for part in s.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


class Sampler(threading.Thread):
    """Samples CPU frequency and package temperature while a run is in progress.

    active_mhz = mean over the allowed CPUs if pinned, else mean of the k fastest CPUs (k = thread count).
    """

    def __init__(self, k, cpus=None, dt=0.5):
        super().__init__(daemon=True)
        self.k, self.cpus, self.dt = k, cpus, dt
        self.ev = threading.Event()
        self.all_f, self.act_f, self.t = [], [], []

    def run(self):
        while not self.ev.is_set():
            fr = cpu_freqs()
            if fr:
                self.all_f.append(sum(fr.values()) / len(fr))
                if self.cpus:
                    sel = [fr[c] for c in self.cpus if c in fr]
                else:
                    sel = sorted(fr.values(), reverse=True)[: self.k]
                if sel:
                    self.act_f.append(sum(sel) / len(sel))
            t = pkg_temp_c()
            if t != "":
                self.t.append(t)
            self.ev.wait(self.dt)

    def stop(self):
        self.ev.set()
        self.join()

    def summary(self):
        avg = lambda x: round(sum(x) / len(x), 1) if x else ""
        return (avg(self.all_f), round(min(self.all_f), 1) if self.all_f else "",
                max(self.t) if self.t else "", avg(self.act_f))


def cpu_busy_pct(dt=1.0):
    def snap():
        v = [int(x) for x in read("/proc/stat").splitlines()[0].split()[1:]]
        return sum(v), v[3] + v[4]
    t0, i0 = snap()
    time.sleep(dt)
    t1, i1 = snap()
    return round(100 * (1 - (i1 - i0) / max(t1 - t0, 1)), 1)


def wait_idle(thr, timeout):
    t0 = time.time()
    while True:
        bg = cpu_busy_pct()
        if bg <= thr or time.time() - t0 > timeout:
            return bg, round(time.time() - t0, 1)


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


def build_cmd(a, m, t, cs):
    cmd = [a.bin, "-m", m, "-t", str(t), "-p", str(a.p), "-n", str(a.n), "-r", "1", "-o", "jsonl"]
    if cs.lower().startswith("0x"):      # same mechanism as E2: llama-bench native mask + strict pinning
        cmd += ["--cpu-mask", cs, "--cpu-strict", "1"]
    elif cs != "none":                   # OS-level restriction only (threads may migrate inside the set)
        cmd = ["taskset", "-c", cs] + cmd
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--threads", nargs="+", type=int, default=[4])
    ap.add_argument("--configs", nargs="+",
                    help="T:CPUSET[:BG] items. CPUSET: 'none' = unpinned; '0x0F' = llama-bench --cpu-mask 0x0F "
                         "--cpu-strict 1 (as in E2); '0-3' or '0,1,4,5' = taskset only. BG = number of 'yes' "
                         "busy-loop processes during the benchmark. e.g. 4:none 4:0x0F 4:0x33 4:0-3 8:none:2")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--p", type=int, default=512, help="prompt tokens")
    ap.add_argument("--n", type=int, default=128, help="generated tokens")
    ap.add_argument("--cooldown", type=float, default=20, help="seconds between runs")
    ap.add_argument("--warmup", type=int, default=1, help="throwaway invocations per model")
    ap.add_argument("--idle-max", type=float, default=1.5, help="max system CPU busy %% before a run starts")
    ap.add_argument("--idle-timeout", type=float, default=120, help="max seconds to wait for idle")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs.csv")
    ap.add_argument("--label", default="baseline")
    a = ap.parse_args()

    if a.configs:
        cfgs = []
        for c in a.configs:
            parts = c.split(":")
            cfgs.append((int(parts[0]), (parts[1] if len(parts) > 1 and parts[1] else "none"),
                         int(parts[2]) if len(parts) > 2 and parts[2] else 0))
    else:
        cfgs = [(t, "none", 0) for t in a.threads]
    if any(cs != "none" and not cs.lower().startswith("0x") for _, cs, _ in cfgs) and not shutil.which("taskset"):
        sys.exit("taskset not found (util-linux)")
    if any(bg for _, _, bg in cfgs) and not shutil.which("yes"):
        sys.exit("'yes' not found (coreutils)")

    plan = [(m, t, cs, bg, r) for m in a.models for (t, cs, bg) in cfgs for r in range(a.reps)]
    random.Random(a.seed).shuffle(plan)

    for m in a.models:
        for k in range(a.warmup):
            print(f"warmup {k + 1}/{a.warmup}: {os.path.basename(m)}")
            subprocess.run(build_cmd(a, m, cfgs[0][0], "none"), capture_output=True, text=True)
            time.sleep(a.cooldown)

    fields = ["ts", "label", "order", "model", "threads", "cpuset", "bg_procs", "rep", "test", "n_tokens", "tok_s",
              "temp_before_c", "temp_after_c", "max_temp_during_c", "loadavg_before", "bg_cpu_busy_pct",
              "idle_wait_s", "mean_mhz_during", "min_mhz_during", "active_mhz", "governor", "no_turbo"]
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for i, (m, t, cs, nbg, r) in enumerate(plan, 1):
            bg, waited = wait_idle(a.idle_max, a.idle_timeout)
            tb = pkg_temp_c()
            la = read("/proc/loadavg").split()[0]
            hogs = [subprocess.Popen(["yes"], stdout=subprocess.DEVNULL) for _ in range(nbg)]
            try:
                if nbg:
                    time.sleep(2)  # let the load generators ramp up before the sampler/benchmark start
                smp = Sampler(t, parse_cpus(cs) if cs != "none" else None)
                smp.start()
                res = subprocess.run(build_cmd(a, m, t, cs), capture_output=True, text=True)
                smp.stop()
            finally:
                for h in hogs:
                    h.terminate()
                for h in hogs:
                    h.wait()
            mf, mnf, mxt, act = smp.summary()
            ta = pkg_temp_c()
            if res.returncode != 0:
                print(f"[{i}/{len(plan)}] FAILED: {res.stderr[-200:]}")
                continue
            for d in parse_objects(res.stdout):
                is_pp = d.get("n_gen", 0) == 0
                w.writerow({
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": a.label, "order": i,
                    "model": os.path.basename(m), "threads": t, "cpuset": cs, "bg_procs": nbg, "rep": r,
                    "test": "pp" if is_pp else "tg",
                    "n_tokens": d.get("n_prompt") if is_pp else d.get("n_gen"),
                    "tok_s": d.get("avg_ts"),
                    "temp_before_c": tb, "temp_after_c": ta, "max_temp_during_c": mxt,
                    "loadavg_before": la, "bg_cpu_busy_pct": bg, "idle_wait_s": waited,
                    "mean_mhz_during": mf, "min_mhz_during": mnf, "active_mhz": act,
                    "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                    "no_turbo": read("/sys/devices/system/cpu/intel_pstate/no_turbo"),
                })
            f.flush()
            print(f"[{i}/{len(plan)}] {os.path.basename(m)} t={t} cpus={cs} bg={nbg} rep={r} "
                  f"idle_wait={waited}s temp {tb}->{ta}C")
            time.sleep(a.cooldown)


if __name__ == "__main__":
    main()
