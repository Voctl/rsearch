#!/usr/bin/env python3
"""Generate the full statistical report from the raw benchmark CSVs.

Reads   data/raw/*.csv  (never modified)
Writes  docs/RESULTS.md                      full human-readable report
        analysis/report_tables/*.csv         machine-readable tables behind every statistic
        README.md                            only the block between the KEY_RESULTS markers

Run from anywhere:  python3 scripts/analysis/make_report.py
Dependencies: numpy, scipy (see requirements.txt). Deterministic: all resampling uses a fixed seed.

Conventions (see docs/METHODS.md for the full definitions)
  CV              100 * sample SD / |mean|
  robust CV       100 * 1.4826 * MAD / |median|
  outlier         observation below 95 % (or above 105 %) of its own group median; never removed
  plug-in n       smallest n with  t_{0.975,n-1} * CV / sqrt(n) <= tolerance  (relative 95 % CI half-width of the mean)
  empirical n     smallest n such that the 95th percentile of |estimate_n / full-sample estimate - 1| over
                  bootstrap resamples is <= tolerance for this n and every larger n up to the observed size
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import math
import platform
import re
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

SEED = 20261129
OUT_LO = 0.95          # below 95 % of group median = low outlier
OUT_HI = 1.05          # above 105 % of group median = high outlier
FIRST_K = 3            # sensitivity: drop the first K invocations of a series
BG_FLAG = 3.0          # sensitivity: pre-run system CPU busy % considered "disturbed"
B_CI = 2000            # bootstrap resamples for confidence intervals
B_N = 1000             # bootstrap resamples per n for the empirical repetition-count analysis
B_E2 = 100000          # bootstrap resamples for the E2 paired median

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "analysis" / "report_tables"
RESULTS = ROOT / "docs" / "RESULTS.md"
README = ROOT / "README.md"

DATASETS = [  # display name, file, role
    ("A-clean", "A_clean.csv", "primary"),
    ("E1-tail", "E1_tail.csv", "primary"),
    ("Stability clean", "stability_clean_1b_q4_t4.csv", "exploratory"),
    ("Stability noisy", "stability_noisy_firefox_1b_q4_t4.csv", "exploratory"),
    ("E2 affinity", "E2_affinity.csv", "primary"),
    ("E3 pinning", "E3_pinning.csv", "primary"),
    ("E4 background load", "E4_bgload.csv", "primary"),
    ("E5 headroom", "E5_headroom.csv", "primary"),
    ("Pilot", "pilot.csv", "exploratory"),
]

# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def short_model(name):
    m = re.match(r"Llama-3\.2-(\d+B)-Instruct-(.+)\.gguf", name)
    return f"{m.group(1)} {m.group(2)}" if m else name


def fmt(x, nd=2, signed=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    if isinstance(x, (int, np.integer)):
        return f"{x:+d}" if signed else f"{x:d}"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def fp(p):
    if p is None or not math.isfinite(p):
        return "–"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def md_table(headers, rows, align=None):
    align = align or ["l"] + ["r"] * (len(headers) - 1)
    sep = [":---" if a == "l" else "---:" for a in align]
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(sep) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([("" if (isinstance(c, float) and not math.isfinite(c)) else c) for c in r])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holm(ps):
    ps = np.asarray(ps, float)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(np.argsort(ps)):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def cliffs(x, y):
    x = np.asarray(x)[:, None]
    y = np.asarray(y)[None, :]
    return float(((x > y).sum() - (x < y).sum()) / (x.shape[0] * y.shape[1]))


def cliffs_label(d):
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def plugin_n(cv_pct, tol_pct):
    if not math.isfinite(cv_pct):
        return None
    if cv_pct == 0:
        return 2
    ns = np.arange(2, 20001)
    h = stats.t.ppf(0.975, ns - 1) * cv_pct / np.sqrt(ns)
    ok = np.nonzero(h <= tol_pct)[0]
    if ok.size:
        return int(ns[ok[0]])
    return max(int(math.ceil((1.96 * cv_pct / tol_pct) ** 2)), 20001)


def describe(v, rng):
    v = np.asarray(v, float)
    n = v.size
    o = {"n": n, "mean": float(v.mean()), "median": float(np.median(v))}
    o["sd"] = float(v.std(ddof=1)) if n > 1 else float("nan")
    o["cv"] = 100 * o["sd"] / abs(o["mean"])
    mad = float(np.median(np.abs(v - o["median"])))
    o["rcv"] = 100 * 1.4826 * mad / abs(o["median"])
    o["q1"], o["q3"] = (float(x) for x in np.percentile(v, [25, 75]))
    o["iqr"] = o["q3"] - o["q1"]
    o["min"], o["max"] = float(v.min()), float(v.max())
    o["skew"] = float(stats.skew(v, bias=False)) if n > 2 and v.std() > 0 else float("nan")
    o["mean_hw_pct"] = 100 * stats.t.ppf(0.975, n - 1) * o["sd"] / math.sqrt(n) / abs(o["mean"])
    meds = np.median(v[rng.integers(0, n, (B_CI, n))], axis=1)
    o["med_lo"], o["med_hi"] = (float(x) for x in np.percentile(meds, [2.5, 97.5]))
    o["n_lo90"] = int((v < 0.90 * o["median"]).sum())
    o["n_lo95"] = int((v < OUT_LO * o["median"]).sum())
    o["n_hi105"] = int((v > OUT_HI * o["median"]).sum())
    for tol in (5, 2, 1):
        o[f"plug{tol}"] = plugin_n(o["cv"], tol)
    return o


def empirical_n(v, rng, tols=(5, 2, 1)):
    """Smallest n whose bootstrap 95th-percentile relative error stays within tol for all larger n."""
    v = np.asarray(v, float)
    N = v.size
    ref = {"mean": v.mean(), "median": float(np.median(v))}
    p95 = {"mean": [], "median": []}
    for n in range(1, N + 1):
        s = v[rng.integers(0, N, (B_N, n))]
        p95["mean"].append(np.percentile(np.abs(s.mean(axis=1) / ref["mean"] - 1) * 100, 95))
        p95["median"].append(np.percentile(np.abs(np.median(s, axis=1) / ref["median"] - 1) * 100, 95))
    out = {}
    for est, arr in p95.items():
        arr = np.asarray(arr)
        for tol in tols:
            bad = np.nonzero(arr > tol)[0]
            if bad.size == 0:
                out[(est, tol)] = 1
            else:
                nn = int(bad[-1]) + 2
                out[(est, tol)] = nn if nn <= N else None
        out[(est, "p95_at_N")] = float(arr[-1])
    return out


def contrast(ref, cmp_, rng):
    ref = np.asarray(ref, float)
    cmp_ = np.asarray(cmp_, float)
    r = np.median(cmp_) / np.median(ref)
    bs = (np.median(cmp_[rng.integers(0, cmp_.size, (B_CI, cmp_.size))], axis=1)
          / np.median(ref[rng.integers(0, ref.size, (B_CI, ref.size))], axis=1))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = float(stats.mannwhitneyu(cmp_, ref, alternative="two-sided").pvalue)
    d = cliffs(cmp_, ref)
    return {"ratio": float(r), "pct": (r - 1) * 100, "lo": (lo - 1) * 100, "hi": (hi - 1) * 100, "p": p, "delta": d}


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------


def parse_ts(s):
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s).replace(tzinfo=None)
    except ValueError:
        return None


def load_dataset(name, path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        for r in reader:
            d = {
                "order": int(r["order"]),
                "test": r["test"],
                "tok": fnum(r["tok_s"]),
                "model": short_model(r["model"]),
                "threads": int(r["threads"]),
                "rep": int(r["rep"]),
                "n_tokens": r["n_tokens"],
                "bg": int(r["bg_procs"]) if "bg_procs" in r else 0,
                "cpuset": r.get("cpuset") or r.get("cpu_mask") or "none",
                "placement": r.get("placement", ""),
                "ts": parse_ts(r.get("ts") or r.get("timestamp")),
                "governor": r.get("governor", ""),
                "no_turbo": r.get("no_turbo", ""),
                "label": r.get("label", ""),
                "temp_before": fnum(r.get("temp_before_c")),
                "temp_after": fnum(r.get("temp_after_c")),
                "tmax": fnum(r.get("max_temp_during_c")),
                "load": fnum(r.get("loadavg_before")),
                "bg_busy": fnum(r.get("bg_cpu_busy_pct")),
                "idle_wait": fnum(r.get("idle_wait_s")),
                "mhz_mean": fnum(r.get("mean_mhz_during")),
                "mhz_active": fnum(r.get("active_mhz")),
            }
            if name == "E2 affinity":
                d["grp"], d["gsort"] = d["placement"], (0 if d["cpuset"] == "0x0F" else 1,)
            elif name == "E3 pinning":
                d["grp"] = f"cpuset={d['cpuset']}"
                d["gsort"] = (["none", "0-3", "0x0F", "0x33"].index(d["cpuset"]) if d["cpuset"] in ("none", "0-3", "0x0F", "0x33") else 9,)
            elif name == "E4 background load":
                d["grp"], d["gsort"] = f"{d['threads']}t bg={d['bg']}", (d["bg"],)
            elif name == "E5 headroom":
                d["grp"], d["gsort"] = f"{d['threads']}t bg={d['bg']}", (d["threads"], d["bg"])
            else:
                d["grp"], d["gsort"] = f"{d['model']} t={d['threads']}", (d["model"], d["threads"])
            rows.append(d)
    return rows, cols


def group_rows(rows):
    g = defaultdict(list)
    for d in rows:
        g[(d["gsort"], d["grp"], d["test"])].append(d)
    return OrderedDict(sorted(g.items(), key=lambda kv: (kv[0][2] != "pp", kv[0][0], kv[0][1])))


# ----------------------------------------------------------------------------------------------
# report sections
# ----------------------------------------------------------------------------------------------


class Report:
    def __init__(self, data, cols, rng):
        self.data, self.cols, self.rng = data, cols, rng
        self.key = OrderedDict()           # headline numbers
        self.md = []
        self.tables = {}                   # csv name -> (header, rows)
        self.groups = {}                   # dataset -> grouped rows
        self.stats = {}                    # (dataset, grp, test) -> describe()
        for name in data:
            self.groups[name] = group_rows(data[name])
        for name, g in self.groups.items():
            for (gs, grp, test), rs in g.items():
                self.stats[(name, grp, test)] = describe([d["tok"] for d in rs], rng)

    def add(self, text=""):
        self.md.append(text)

    def has(self, name):
        return name in self.data

    # -- 1. inventory -------------------------------------------------------------------------
    def inventory(self):
        sums = {}
        sfile = RAW / "SHA256SUMS"
        if sfile.exists():
            for line in sfile.read_text().splitlines():
                if line.strip():
                    h, p = line.split(None, 1)
                    sums[Path(p.strip()).name] = h
        rows = []
        csvrows = []
        for name, fname, role in DATASETS:
            if name not in self.data:
                continue
            rs = self.data[name]
            inv = len({d["order"] for d in rs})
            ts = [d["ts"] for d in rs if d["ts"]]
            first, last = (min(ts), max(ts)) if ts else (None, None)
            dur = (last - first).total_seconds() / 3600 if ts else float("nan")
            digest = sha256(RAW / fname)
            ok = "OK" if sums.get(fname) == digest else ("MISSING" if fname not in sums else "MISMATCH")
            rows.append([name, f"`{fname}`", role, len(rs), inv, first.strftime("%Y-%m-%d %H:%M") if first else "–",
                         last.strftime("%Y-%m-%d %H:%M") if last else "–", fmt(dur, 2), ok, f"`{digest[:12]}…`"])
            csvrows.append([name, fname, role, len(rs), inv, first, last, dur, ok, digest])
        self.tables["inventory"] = (["dataset", "file", "role", "rows", "invocations", "first_ts", "last_ts",
                                     "duration_h", "sha256_check", "sha256"], csvrows)
        tot_rows = sum(len(v) for v in self.data.values())
        tot_inv = sum(len({d["order"] for d in v}) for v in self.data.values())
        self.key["total_rows"], self.key["total_inv"], self.key["n_datasets"] = tot_rows, tot_inv, len(self.data)
        self.add("## 1. Data inventory and integrity\n")
        self.add(md_table(["Dataset", "File", "Role", "Rows", "Invocations", "First timestamp", "Last timestamp",
                           "Span (h)", "SHA-256 vs SHA256SUMS", "SHA-256 (prefix)"], rows,
                          ["l", "l", "l", "r", "r", "l", "l", "r", "l", "l"]))
        self.add(f"\nTotal: **{tot_rows:,}** throughput observations from **{tot_inv:,}** benchmark invocations "
                 f"in **{len(self.data)}** datasets (each invocation yields one `pp` and one `tg` row). "
                 "Timestamps are the machine's local time (UTC+04:00); the E2 file stores them with an explicit offset.\n")
        # telemetry availability
        tel_cols = ["temp_before_c", "temp_after_c", "max_temp_during_c", "loadavg_before", "bg_cpu_busy_pct", "idle_wait_s",
                    "mean_mhz_before", "mean_mhz_during", "min_mhz_during", "mean_top_t_mhz", "active_mhz", "elapsed_s",
                    "rapl_pl1_uw"]
        rows = []
        for name, fname, role in DATASETS:
            if name in self.cols:
                rows.append([name] + ["✓" if c in self.cols[name] else "·" for c in tel_cols])
        self.add("### Telemetry columns present per dataset\n")
        self.add(md_table(["Dataset"] + [f"`{c}`" for c in tel_cols], rows, ["l"] + ["c"] * len(tel_cols)))
        self.add("\n✓ = column present, · = absent. Absent telemetry must not be read as zero. "
                 "`mean_mhz_during` averages all 8 logical CPUs (idle CPUs pull it down); `active_mhz` averages only the CPUs "
                 "the benchmark may use (see `data/README.md`).\n")

    # -- 2. quality ---------------------------------------------------------------------------
    def quality(self):
        self.add("## 2. Data-quality checks\n")
        checks = []
        for name, fname, role in DATASETS:
            if name not in self.data:
                continue
            rs = self.data[name]
            orders = sorted({d["order"] for d in rs})
            by_order = defaultdict(list)
            for d in rs:
                by_order[d["order"]].append(d["test"])
            paired = all(sorted(v) == ["pp", "tg"] for v in by_order.values())
            nt_ok = all(d["n_tokens"] == ("512" if d["test"] == "pp" else "128") for d in rs)
            finite = all(math.isfinite(d["tok"]) and d["tok"] > 0 for d in rs)
            contiguous = orders == list(range(1, len(orders) + 1))
            keys = [(d["order"], d["test"]) for d in rs]
            dup = len(keys) - len(set(keys))
            ts_ok = True
            pp = sorted((d for d in rs if d["test"] == "pp"), key=lambda d: d["order"])
            if all(d["ts"] for d in pp):
                ts_ok = all(a["ts"] <= b["ts"] for a, b in zip(pp, pp[1:]))
            gov = sorted({d["governor"] for d in rs})
            nt = sorted({d["no_turbo"] for d in rs})
            sizes = [len(v) for (gs, grp, test), v in self.groups[name].items()]
            checks.append([name, "yes" if paired else "NO", "yes" if nt_ok else "NO", "yes" if finite else "NO", dup,
                           "yes" if contiguous else "NO", "yes" if ts_ok else "NO", "/".join(gov), "/".join(nt),
                           f"{min(sizes)}–{max(sizes)}" if min(sizes) != max(sizes) else str(min(sizes))])
        self.tables["quality_checks"] = (["dataset", "pp_tg_paired", "n_tokens_ok", "tok_s_finite_positive", "duplicates",
                                          "orders_contiguous", "timestamps_monotonic", "governor", "no_turbo",
                                          "observations_per_group"], checks)
        self.add(md_table(["Dataset", "PP/TG paired", "n_tokens 512/128", "tok/s finite > 0", "Duplicate keys",
                           "Order 1..N contiguous", "Timestamps monotonic", "Governor", "no_turbo", "Obs. per group"],
                          checks, ["l", "c", "c", "c", "r", "c", "c", "l", "l", "r"]))
        # inter-invocation intervals
        rows, csvrows = [], []
        for name, fname, role in DATASETS:
            if name not in self.data:
                continue
            pp = sorted((d for d in self.data[name] if d["test"] == "pp" and d["ts"]), key=lambda d: d["order"])
            if len(pp) < 3:
                continue
            gaps = np.array([(b["ts"] - a["ts"]).total_seconds() for a, b in zip(pp, pp[1:])])
            med = float(np.median(gaps))
            big = [(pp[i + 1]["order"], gaps[i]) for i in range(len(gaps)) if gaps[i] > 3 * med]
            rows.append([name, fmt(med, 1), fmt(float(np.percentile(gaps, 95)), 1), fmt(float(gaps.max()), 1), len(big),
                         ", ".join(f"#{o} ({g/60:.1f} min)" for o, g in big[:6]) + (" …" if len(big) > 6 else "")])
            csvrows.append([name, med, float(np.percentile(gaps, 95)), float(gaps.max()), len(big)])
        self.tables["inter_invocation_intervals"] = (["dataset", "median_s", "p95_s", "max_s", "n_gt_3x_median"], csvrows)
        self.add("\n### Time between consecutive invocations\n")
        self.add(md_table(["Dataset", "Median (s)", "95th pct (s)", "Max (s)", "Intervals > 3× median", "Where (order, length)"],
                          rows, ["l", "r", "r", "r", "r", "l"]))
        self.add("\nIntervals include the run itself, the 20 s cool-down and (E3–E5) the idle wait. "
                 "Long intervals are timestamped events (suspend, interruption, slow runs) and are listed, not removed.\n")

    # -- 3. descriptive -----------------------------------------------------------------------
    def descriptive(self):
        self.add("## 3. Descriptive statistics per group\n")
        self.add("Columns: `n` observations; median with bootstrap 95 % CI (2,000 resamples); mean; SD; CV; robust CV "
                 "(MAD-based); IQR; min/max; skewness (bias-corrected); counts of observations "
                 f"below {int(OUT_LO*100)} % / above {int(OUT_HI*100)} % of the group median (`low`/`high`); plug-in repetitions "
                 "for a ±5 % and ±2 % relative 95 % CI half-width of the mean. Nothing is excluded.\n")
        allrows = []
        order = ["A-clean", "E1-tail", "Stability clean", "Stability noisy", "E2 affinity", "E3 pinning",
                 "E4 background load", "E5 headroom"]
        letters = "ABCDEFGH"
        for li, name in enumerate([n for n in order if n in self.data]):
            g = self.groups[name]
            self.add(f"### 3.{li + 1} {name}\n")
            desc = {"A-clean": "4 model/quantization variants × threads 1/2/4/8, 20 repetitions each.",
                    "E1-tail": "1B Q4_K_M and Q8_0 × threads 6/7/8, 50 repetitions each.",
                    "Stability clean": "1B Q4_K_M, 4 threads, 20 repetitions, clean desktop.",
                    "Stability noisy": "1B Q4_K_M, 4 threads, 20 repetitions, Firefox running (separate session; descriptive only).",
                    "E2 affinity": "1B Q8_0, 4 threads, strict masks 0x0F (4 physical cores) vs 0x33 (2 cores × SMT), 30 paired repetitions.",
                    "E3 pinning": "1B Q8_0, 4 threads, four placements, 30 randomized repetitions each.",
                    "E4 background load": "1B Q4_K_M, 8 threads, 0/1/2 `yes` busy-loop processes, 30 repetitions each.",
                    "E5 headroom": "1B Q4_K_M, 4 threads with 0/1/2 and 7 threads with 0/1 `yes` processes, 20 repetitions each."}[name]
            self.add(desc + "\n")
            for test in ("pp", "tg"):
                rows = []
                for (gs, grp, t), rs in g.items():
                    if t != test:
                        continue
                    s = self.stats[(name, grp, t)]
                    rows.append([grp, s["n"], fmt(s["median"]), f"[{fmt(s['med_lo'])}, {fmt(s['med_hi'])}]", fmt(s["mean"]),
                                 fmt(s["sd"], 3), fmt(s["cv"]), fmt(s["rcv"]), fmt(s["iqr"]), fmt(s["min"]), fmt(s["max"]),
                                 fmt(s["skew"]), s["n_lo95"], s["n_hi105"], f"{s['plug5']} / {s['plug2']}"])
                    allrows.append([name, grp, t, s["n"], s["mean"], s["median"], s["med_lo"], s["med_hi"], s["sd"], s["cv"],
                                    s["rcv"], s["q1"], s["q3"], s["iqr"], s["min"], s["max"], s["skew"], s["mean_hw_pct"],
                                    s["n_lo90"], s["n_lo95"], s["n_hi105"], s["plug5"], s["plug2"], s["plug1"]])
                self.add(f"**{'Prompt processing (PP, 512 tokens)' if test == 'pp' else 'Token generation (TG, 128 tokens)'}** (tokens/s)\n")
                self.add(md_table(["Group", "n", "Median", "Median 95 % CI", "Mean", "SD", "CV %", "Robust CV %", "IQR", "Min",
                                   "Max", "Skew", "Low", "High", "Plug-in n (5 % / 2 %)"], rows,
                                  ["l"] + ["r"] * 14))
                self.add("")
        self.tables["group_statistics"] = (
            ["dataset", "group", "test", "n", "mean", "median", "median_ci95_low", "median_ci95_high", "sd", "cv_pct",
             "robust_cv_pct", "q1", "q3", "iqr", "min", "max", "skewness", "mean_ci95_halfwidth_pct", "n_below_90pct_median",
             "n_below_95pct_median", "n_above_105pct_median", "plugin_n_5pct", "plugin_n_2pct", "plugin_n_1pct"], allrows)

    # -- 4. repetition counts -----------------------------------------------------------------
    def repetition_counts(self):
        self.add("## 4. How many repetitions? Plug-in and empirical analysis\n")
        prim = [n for n in ("A-clean", "E1-tail") if n in self.data]
        rows_pl, csv_rows = [], []
        emp = {}
        names = [n for n, _, _ in DATASETS if n in self.data and n != "Pilot"]
        for name in names:
            for (gs, grp, test), rs in self.groups[name].items():
                v = [d["tok"] for d in rs]
                if len(v) < 10:
                    continue
                emp[(name, grp, test)] = empirical_n(v, self.rng)
        for (name, grp, test), e in emp.items():
            s = self.stats[(name, grp, test)]
            csv_rows.append([name, grp, test, s["n"], s["cv"], s["rcv"], s["plug5"], s["plug2"], s["plug1"],
                             e[("mean", 5)], e[("mean", 2)], e[("mean", 1)], e[("median", 5)], e[("median", 2)], e[("median", 1)],
                             e[("mean", "p95_at_N")], e[("median", "p95_at_N")]])
        self.tables["repetition_counts"] = (
            ["dataset", "group", "test", "n_observed", "cv_pct", "robust_cv_pct", "plugin_n_5pct", "plugin_n_2pct",
             "plugin_n_1pct", "empirical_mean_n_5pct", "empirical_mean_n_2pct", "empirical_mean_n_1pct",
             "empirical_median_n_5pct", "empirical_median_n_2pct", "empirical_median_n_1pct",
             "mean_p95_rel_error_pct_at_N", "median_p95_rel_error_pct_at_N"], csv_rows)

        # primary 44 groups
        pg = [(k, self.stats[k], emp[k]) for k in emp if k[0] in prim]
        n44 = len(pg)
        if n44:
            at5 = sum(s["mean_hw_pct"] <= 5 for _, s, _ in pg)
            at2 = sum(s["mean_hw_pct"] <= 2 for _, s, _ in pg)
            m5 = max(s["plug5"] for _, s, _ in pg)
            m2 = max(s["plug2"] for _, s, _ in pg)
            top = sorted(pg, key=lambda x: -x[1]["cv"])[:2]
            self.key.update({"prim_groups": n44, "prim_at5": at5, "prim_at2": at2, "prim_max5": m5, "prim_max2": m2,
                             "prim_top": [(k, s["cv"], s["plug5"], s["plug2"]) for k, s, _ in top]})
            med_cv = float(np.median([s["cv"] for _, s, _ in pg]))
            self.key["prim_median_cv"] = med_cv
            self.add("### 4.1 Primary datasets (A-clean + E1-tail)\n")
            self.add(f"- **{n44}** model/thread/phase groups. At the observed sample sizes the 95 % CI half-width of the mean is "
                     f"≤ 5 % in **{at5}/{n44}** groups and ≤ 2 % in **{at2}/{n44}** groups.\n"
                     f"- Plug-in repetitions needed: **max {m5}** for a ±5 % target and **max {m2}** for ±2 %; the median group CV is "
                     f"**{med_cv:.2f} %**.\n"
                     f"- The two highest-variance groups are {', '.join(f'{k[0]} {k[1]} {k[2].upper()} (CV {s:.2f} %)' for k, s, _, _ in self.key['prim_top'])}. "
                     "Section 5 shows how much of this depends on a few early invocations.\n")
            # distribution table
            def dist(vals):
                a = np.array([x for x in vals if x is not None], float)
                return [fmt(float(np.median(a)), 1), fmt(float(np.percentile(a, 90)), 1), fmt(float(a.max()), 0)] if a.size else ["–"] * 3
            rows = [
                ["Plug-in, mean, ±5 %"] + dist([s["plug5"] for _, s, _ in pg]),
                ["Plug-in, mean, ±2 %"] + dist([s["plug2"] for _, s, _ in pg]),
                ["Plug-in, mean, ±1 %"] + dist([s["plug1"] for _, s, _ in pg]),
                ["Empirical, mean, ±5 %"] + dist([e[("mean", 5)] for _, _, e in pg]),
                ["Empirical, mean, ±2 %"] + dist([e[("mean", 2)] for _, _, e in pg]),
                ["Empirical, median, ±5 %"] + dist([e[("median", 5)] for _, _, e in pg]),
                ["Empirical, median, ±2 %"] + dist([e[("median", 2)] for _, _, e in pg]),
                ["Empirical, median, ±1 %"] + dist([e[("median", 1)] for _, _, e in pg]),
            ]
            nr = {t: sum(e[("mean", t)] is None for _, _, e in pg) for t in (5, 2, 1)}
            nrm = {t: sum(e[("median", t)] is None for _, _, e in pg) for t in (5, 2, 1)}
            self.add(md_table(["Repetition-count estimate (across the 44 groups)", "Median", "90th pct", "Max"], rows))
            self.add(f"\nEmpirical counts are bounded by the observed size (20 or 50), so groups whose spread never "
                     f"reaches the tolerance are counted as \"not reached\": mean estimator ±5/±2/±1 %: {nr[5]}/{nr[2]}/{nr[1]} groups; "
                     f"median estimator: {nrm[5]}/{nrm[2]}/{nrm[1]} groups. Excluded from the percentiles above.\n")
            self.key["emp_mean2_max"] = max([e[("mean", 2)] for _, _, e in pg if e[("mean", 2)] is not None] or [None])
            self.key["emp_med2_max"] = max([e[("median", 2)] for _, _, e in pg if e[("median", 2)] is not None] or [None])
            # hardest groups
            hard = sorted(pg, key=lambda x: -(x[1]["plug2"]))[:8]
            rows = [[f"{k[0]} {k[1]} {k[2].upper()}", s["n"], fmt(s["cv"]), fmt(s["rcv"]), s["plug5"], s["plug2"],
                     e[("mean", 2)] if e[("mean", 2)] is not None else "not reached",
                     e[("median", 2)] if e[("median", 2)] is not None else "not reached"] for k, s, e in hard]
            self.add("**Groups needing the most repetitions (±2 % target):**\n")
            self.add(md_table(["Group", "n", "CV %", "Robust CV %", "Plug-in n (5 %)", "Plug-in n (2 %)",
                               "Empirical n, mean (2 %)", "Empirical n, median (2 %)"], rows))
            self.add("\nThe robust CV (and the median-based empirical count) is far smaller than the CV wherever a few "
                     "low outliers inflate the SD: the repetition count depends on the estimator, not only on the machine.\n")

        # all clean groups
        clean = []
        for (name, grp, test), s in self.stats.items():
            if name in ("A-clean", "E1-tail", "Stability clean"):
                clean.append((name, grp, test, s))
            elif name == "E3 pinning" and grp in ("cpuset=none", "cpuset=0-3", "cpuset=0x0F", "cpuset=0x33"):
                clean.append((name, grp, test, s))
            elif name == "E4 background load" and grp.endswith("bg=0"):
                clean.append((name, grp, test, s))
            elif name == "E5 headroom" and grp.endswith("bg=0"):
                clean.append((name, grp, test, s))
        if clean:
            cvs = np.array([s["cv"] for *_, s in clean])
            rc = np.array([s["rcv"] for *_, s in clean])
            self.key["clean_groups"] = len(clean)
            self.key["clean_median_cv"] = float(np.median(cvs))
            self.key["clean_p90_cv"] = float(np.percentile(cvs, 90))
            self.key["clean_share_lt2"] = float((cvs < 2).mean() * 100)
            self.key["clean_median_rcv"] = float(np.median(rc))
            self.add("### 4.2 All quiet-machine groups pooled\n")
            self.add(f"Pooling every group measured without a competing process (A-clean, E1-tail, stability clean, E3, and the "
                     f"zero-load arms of E4/E5; **{len(clean)}** groups): median CV **{np.median(cvs):.2f} %**, 90th percentile "
                     f"**{np.percentile(cvs, 90):.2f} %**, maximum **{cvs.max():.2f} %**; median robust CV **{np.median(rc):.2f} %**; "
                     f"**{(cvs < 2).mean() * 100:.0f} %** of groups have CV below 2 %.\n")
        # noisy contrast
        if self.has("Stability clean") and self.has("Stability noisy"):
            rows = []
            for test in ("pp", "tg"):
                c = self.stats[("Stability clean", "1B Q4_K_M t=4", test)]
                n_ = self.stats[("Stability noisy", "1B Q4_K_M t=4", test)]
                rows.append([test.upper(), fmt(c["median"]), fmt(c["cv"]), fmt(c["rcv"]), fmt(n_["median"]), fmt(n_["cv"]),
                             fmt(n_["rcv"]), fmt(n_["cv"] / c["cv"], 1) + "×", fmt(100 * (n_["median"] / c["median"] - 1), 1, True),
                             plugin_n(n_["cv"], 5), plugin_n(n_["cv"], 2)])
                self.key[f"noisy_{test}"] = (c["cv"], n_["cv"], 100 * (n_["median"] / c["median"] - 1))
            self.add("### 4.3 Clean vs. Firefox-open session (descriptive, not randomized)\n")
            self.add(md_table(["Phase", "Clean median", "Clean CV %", "Clean rCV %", "Noisy median", "Noisy CV %", "Noisy rCV %",
                               "CV ratio", "Median change %", "Noisy plug-in n (5 %)", "Noisy plug-in n (2 %)"], rows))
            self.add("\nThe two sessions were collected back to back, not interleaved. The contrast is descriptive; "
                     "§8 gives controlled load experiments.\n")

    # -- 5. sensitivity -----------------------------------------------------------------------
    def sensitivity(self):
        self.add("## 5. Sensitivity of the repetition-count result\n")
        if not self.has("A-clean"):
            return
        name = "A-clean"
        rs = self.data[name]
        # (a) drop first K invocations
        rows, csv_rows = [], []
        maxes = {"all": [0, 0], "cut": [0, 0]}
        cuts = {}
        for (gs, grp, test), g in self.groups[name].items():
            v_all = [d["tok"] for d in g]
            v_cut = [d["tok"] for d in g if d["order"] > FIRST_K]
            sa, sc = describe(v_all, self.rng), describe(v_cut, self.rng)
            cuts[(grp, test)] = (sa, sc, len(v_all) - len(v_cut))
            maxes["all"] = [max(maxes["all"][0], sa["plug5"]), max(maxes["all"][1], sa["plug2"])]
            maxes["cut"] = [max(maxes["cut"][0], sc["plug5"]), max(maxes["cut"][1], sc["plug2"])]
            csv_rows.append([grp, test, len(v_all), sa["cv"], sa["plug5"], sa["plug2"], len(v_cut), sc["cv"], sc["plug5"], sc["plug2"]])
        changed = sorted([(k, v) for k, v in cuts.items() if v[2] > 0], key=lambda kv: -kv[1][0]["cv"])
        for (grp, test), (sa, sc, k) in changed:
            rows.append([f"{grp} {test.upper()}", sa["n"], fmt(sa["cv"]), sa["plug5"], sa["plug2"], sc["n"], fmt(sc["cv"]),
                         sc["plug5"], sc["plug2"]])
        self.tables["sensitivity_first_k"] = (["group", "test", "n_all", "cv_all", "plug5_all", "plug2_all", "n_cut", "cv_cut",
                                               "plug5_cut", "plug2_cut"], csv_rows)
        first_orders = sorted({d["order"] for d in rs if d["order"] <= FIRST_K})
        cfgs = [f"{d['model']} t={d['threads']}" for d in rs if d["order"] <= FIRST_K and d["test"] == "pp"]
        self.key["firstk"] = {"k": FIRST_K, "all": maxes["all"], "cut": maxes["cut"]}
        self.add(f"### 5.1 Dropping the first {FIRST_K} invocations of A-clean (sensitivity only; no data are removed)\n")
        self.add(f"Invocations 1–{FIRST_K} of the series were {', '.join(cfgs)}. Groups that contain at least one of them, "
                 "with and without those invocations:\n")
        self.add(md_table(["Group", "n", "CV %", "Plug-in n (5 %)", "Plug-in n (2 %)", "n without", "CV % without",
                           "Plug-in n (5 %) without", "Plug-in n (2 %) without"], rows))
        self.add(f"\nAcross all 32 A-clean groups the largest plug-in count falls from **{maxes['all'][0]} → {maxes['cut'][0]}** "
                 f"(±5 %) and **{maxes['all'][1]} → {maxes['cut'][1]}** (±2 %) when invocations 1–{FIRST_K} are set aside. "
                 "The rule for keeping them is unchanged: they remain in every primary statistic.\n")
        # (b) disturbed invocations
        self.add(f"### 5.2 Pre-run background CPU activity (≥ {BG_FLAG:g} %) and low outliers\n")
        for dsname in [n for n in ("A-clean", "E1-tail") if n in self.data]:
            data = self.data[dsname]
            med = {}
            for (gs, grp, test), g in self.groups[dsname].items():
                med[(grp, test)] = float(np.median([d["tok"] for d in g]))
            inv = defaultdict(lambda: {"flag": False, "out": False, "info": None})
            for d in data:
                e = inv[d["order"]]
                if d["test"] == "pp":
                    e["flag"] = math.isfinite(d["bg_busy"]) and d["bg_busy"] >= BG_FLAG
                    e["info"] = (d["order"], d["ts"], d["grp"], d["bg_busy"], d["load"])
                if d["tok"] < OUT_LO * med[(d["grp"], d["test"])]:
                    e["out"] = True
            a = sum(1 for e in inv.values() if e["flag"] and e["out"])
            b = sum(1 for e in inv.values() if e["flag"] and not e["out"])
            c = sum(1 for e in inv.values() if not e["flag"] and e["out"])
            dd = sum(1 for e in inv.values() if not e["flag"] and not e["out"])
            if a + b == 0:
                self.add(f"- **{dsname}:** no invocation had pre-run background CPU activity ≥ {BG_FLAG:g} %; "
                         f"{c} of {len(inv)} invocations contain a low outlier.\n")
                continue
            odds, p = stats.fisher_exact([[a, b], [c, dd]])
            self.add(f"- **{dsname}:** {a + b} of {len(inv)} invocations started with pre-run background CPU activity "
                     f"≥ {BG_FLAG:g} %. **{a}** of them contain a low outlier (< {int(OUT_LO*100)} % of the group median) versus "
                     f"**{c}** of the other {c + dd} (Fisher exact two-sided p = {fp(p)}).\n")
            self.key[f"bgflag_{dsname}"] = (a, a + b, c, c + dd, p)
            rows = []
            for o in sorted(inv):
                e = inv[o]
                if e["flag"]:
                    _, ts, grp, bgb, ld = e["info"]
                    rows.append([o, ts.strftime("%m-%d %H:%M:%S") if ts else "–", grp, fmt(bgb, 1), fmt(ld, 2), "yes" if e["out"] else "no"])
            self.add(md_table(["Invocation", "Time", "Configuration", "Pre-run busy %", "Load avg", "Low outlier in PP/TG"], rows,
                              ["r", "l", "l", "r", "r", "l"]))
            self.add("")
        self.add("The association is observational: the pre-run window (1 s) detects activity at the start of a run, "
                 "not during it, and the first invocations of a session also coincide with the end of setup activity.\n")
        # (c) E5 order-1
        if self.has("E5 headroom"):
            g = [d for d in self.data["E5 headroom"] if d["order"] == 1 and d["test"] == "pp"]
            if g:
                d = g[0]
                gv = [x["tok"] for x in self.data["E5 headroom"] if x["grp"] == d["grp"] and x["test"] == "pp"]
                gv_wo = [x["tok"] for x in self.data["E5 headroom"] if x["grp"] == d["grp"] and x["test"] == "pp" and x["order"] != 1]
                s1, s2 = describe(gv, self.rng), describe(gv_wo, self.rng)
                self.key["e5_order1"] = (d["idle_wait"], d["tok"], s1["median"], s1["cv"], s2["median"], s2["cv"])
                self.add("### 5.3 E5 invocation 1\n")
                self.add(f"Invocation 1 of E5 ({d['grp']}, PP) waited {fmt(d['idle_wait'], 1)} s for the machine to become idle because "
                         f"other operations were running on it. Its PP value is {fmt(d['tok'], 1)} tok/s. Group median with / without "
                         f"it: {fmt(s1['median'])} / {fmt(s2['median'])} tok/s; CV {fmt(s1['cv'])} % / {fmt(s2['cv'])} %. "
                         "The row is retained (see `data/raw/README.md`).\n")
        # (d) same config across series: t=8 1B Q4
        self.add("### 5.4 Is 8-thread variability a property of the configuration or of the session?\n")
        rows = []
        for ds, flt in (("A-clean", lambda g: g == "1B Q4_K_M t=8"), ("E1-tail", lambda g: g == "1B Q4_K_M t=8"),
                        ("E4 background load", lambda g: g == "8t bg=0")):
            if ds not in self.data:
                continue
            for test in ("pp", "tg"):
                for (gs, grp, t), g in self.groups[ds].items():
                    if t == test and flt(grp):
                        s = self.stats[(ds, grp, t)]
                        rows.append([ds, test.upper(), s["n"], fmt(s["median"]), fmt(s["cv"]), fmt(s["rcv"]), fmt(s["min"]),
                                     s["n_lo95"]])
        self.add("1B Q4_K_M with 8 threads, no competing process, three separate sessions:\n")
        self.add(md_table(["Session", "Phase", "n", "Median", "CV %", "Robust CV %", "Min", "Observations < 95 % of median"], rows))
        self.add("")

    # -- 6. time structure --------------------------------------------------------------------
    def time_structure(self):
        self.add("## 6. Time structure: order effects and drift\n")
        rows, csvrows = [], []
        for name, fname, role in DATASETS:
            if name not in self.data or name == "Pilot":
                continue
            for test in ("pp", "tg"):
                xs, ys = [], []
                for (gs, grp, t), g in self.groups[name].items():
                    if t != test:
                        continue
                    med = np.median([d["tok"] for d in g])
                    for d in g:
                        xs.append(d["order"])
                        ys.append(d["tok"] / med - 1)
                xs, ys = np.array(xs), np.array(ys)
                rho, p = stats.spearmanr(xs, ys)
                n = len(xs)
                lo, hi = np.percentile(xs, [100 / 3, 200 / 3])
                first = float(np.median(ys[xs <= lo])) * 100
                last = float(np.median(ys[xs > hi])) * 100
                rows.append([name, test.upper(), n, fmt(float(rho), 2), fp(float(p)), fmt(first, 2, True), fmt(last, 2, True),
                             fmt(last - first, 2, True)])
                csvrows.append([name, test, n, float(rho), float(p), first, last])
        self.tables["time_structure"] = (["dataset", "test", "n", "spearman_rho", "p", "median_dev_first_third_pct",
                                          "median_dev_last_third_pct"], csvrows)
        self.add("Each observation is expressed as its relative deviation from its own group median, pooled within a dataset, and "
                 "correlated (Spearman) with invocation order. The first and last thirds of the series are compared by the median "
                 "deviation. Because order is randomized across configurations, a monotone drift would show up as a non-zero "
                 "correlation and a first/last difference.\n")
        self.add(md_table(["Dataset", "Phase", "n", "Spearman ρ", "p", "Median dev. first third %", "Median dev. last third %",
                           "Last − first (pp)"], rows))
        self.add("\nThe p-values are descriptive (observations within a group are not exchangeable with a pooled sample); read ρ "
                 "and the first/last difference as the effect size.\n")

    # -- 7. placement -------------------------------------------------------------------------
    def placement(self):
        self.add("## 7. CPU placement and SMT\n")
        if self.has("E2 affinity"):
            rs = self.data["E2 affinity"]
            by = defaultdict(dict)
            first_placement = {}
            for d in rs:
                by[(d["rep"], d["test"])][d["placement"]] = d
                if d["test"] == "pp":
                    first_placement.setdefault(d["rep"], (d["order"], d["placement"]))
                    if d["order"] < first_placement[d["rep"]][0]:
                        first_placement[d["rep"]] = (d["order"], d["placement"])
            self.add("### 7.1 E2: paired comparison (30 randomized pairs)\n")
            rows, csvrows = [], []
            for test in ("pp", "tg"):
                reps = sorted({k[0] for k in by if k[1] == test})
                ph = np.array([by[(r, test)]["physical_4cores"]["tok"] for r in reps])
                sm = np.array([by[(r, test)]["smt_2cores"]["tok"] for r in reps])
                eff = 100 * (sm / ph - 1)
                boots = np.median(eff[self.rng.integers(0, eff.size, (B_E2, eff.size))], axis=1)
                lo, hi = np.percentile(boots, [2.5, 97.5])
                try:
                    pw = float(stats.wilcoxon(eff, method="exact").pvalue)
                except TypeError:
                    pw = float(stats.wilcoxon(eff, mode="exact").pvalue)
                k = int((eff > 0).sum()) if test == "tg" else int((eff < 0).sum())
                try:
                    ps = float(stats.binomtest(k, eff.size, 0.5).pvalue)
                except AttributeError:
                    ps = float(stats.binom_test(k, eff.size, 0.5))
                wo1 = float(np.median(eff[[i for i, r in enumerate(reps) if r != 1]]))
                phys_first = np.array([first_placement[r][1] == "physical_4cores" for r in reps])
                mw = float(stats.mannwhitneyu(eff[phys_first], eff[~phys_first]).pvalue)
                rows.append([test.upper(), len(reps), fmt(float(np.median(ph))), fmt(float(np.median(sm))),
                             fmt(float(np.median(eff)), 2, True), f"[{fmt(float(lo), 2, True)}, {fmt(float(hi), 2, True)}]",
                             fmt(float(eff.mean()), 2, True), f"{fmt(float(eff.min()), 1, True)} … {fmt(float(eff.max()), 1, True)}",
                             f"{k}/{eff.size}", fp(pw), fp(ps), fmt(wo1, 2, True), fp(mw)])
                csvrows.append([test, len(reps), float(np.median(ph)), float(np.median(sm)), float(np.median(eff)), float(lo),
                                float(hi), float(eff.mean()), float(eff.min()), float(eff.max()), k, pw, ps, wo1, mw])
                self.key[f"e2_{test}"] = (float(np.median(eff)), float(lo), float(hi), k, eff.size)
            self.tables["e2_paired"] = (["test", "pairs", "physical_median", "smt_median", "median_effect_pct", "ci95_low", "ci95_high",
                                         "mean_effect_pct", "min_effect_pct", "max_effect_pct", "same_direction_pairs", "wilcoxon_p",
                                         "sign_test_p", "median_effect_excluding_pair1_pct", "order_effect_mwu_p"], csvrows)
            self.add(md_table(["Phase", "Pairs", "4 cores median", "2 cores + SMT median", "Median paired effect %",
                               "Bootstrap 95 % CI", "Mean effect %", "Range of pair effects %", "Same direction",
                               "Wilcoxon p", "Sign-test p", "Median excl. pair 1 %", "Order-effect p (MWU)"], rows,
                              ["l"] + ["r"] * 12))
            self.add("\nPair effect = 100 × (SMT / physical − 1). CI: percentile bootstrap of the median of the 30 pair effects "
                     f"({B_E2:,} resamples). The order-effect column compares pair effects between pairs where the physical "
                     "condition ran first and pairs where the SMT condition ran first.\n")
        if self.has("E3 pinning"):
            self.add("### 7.2 E3: four placements, randomized, 30 repetitions each\n")
            g = self.groups["E3 pinning"]
            ref_grp = "cpuset=none"
            rows, csvrows = [], []
            for test in ("pp", "tg"):
                base = [d["tok"] for (gs, grp, t), rs in g.items() if t == test and grp == ref_grp for d in rs]
                comps = [grp for (gs, grp, t) in g if t == test and grp != ref_grp]
                res = {grp: contrast(base, [d["tok"] for d in g[(next(k[0] for k in g if k[1] == grp and k[2] == test), grp, test)]], self.rng)
                       for grp in comps}
                adj = dict(zip(comps, holm([res[c]["p"] for c in comps])))
                for grp in comps:
                    c = res[grp]
                    rows.append([test.upper(), grp, fmt(c["pct"], 2, True), f"[{fmt(c['lo'], 2, True)}, {fmt(c['hi'], 2, True)}]",
                                 fp(c["p"]), fp(float(adj[grp])), fmt(c["delta"], 2), cliffs_label(c["delta"])])
                    csvrows.append(["E3", test, grp, ref_grp, c["pct"], c["lo"], c["hi"], c["p"], float(adj[grp]), c["delta"]])
                    self.key[f"e3_{test}_{grp}"] = (c["pct"], c["lo"], c["hi"])
                # SMT vs strict physical
                a = [d["tok"] for (gs, grp, t), rs in g.items() if t == test and grp == "cpuset=0x0F" for d in rs]
                b = [d["tok"] for (gs, grp, t), rs in g.items() if t == test and grp == "cpuset=0x33" for d in rs]
                if a and b:
                    c = contrast(a, b, self.rng)
                    rows.append([test.upper(), "cpuset=0x33 vs cpuset=0x0F", fmt(c["pct"], 2, True),
                                 f"[{fmt(c['lo'], 2, True)}, {fmt(c['hi'], 2, True)}]", fp(c["p"]), "–", fmt(c["delta"], 2),
                                 cliffs_label(c["delta"])])
                    csvrows.append(["E3", test, "cpuset=0x33", "cpuset=0x0F", c["pct"], c["lo"], c["hi"], c["p"], "", c["delta"]])
                    self.key[f"e3_smt_{test}"] = (c["pct"], c["lo"], c["hi"], c["p"])
            self.tables["e3_contrasts"] = (["experiment", "test", "condition", "reference", "median_change_pct", "ci95_low",
                                            "ci95_high", "mannwhitney_p", "holm_adjusted_p", "cliffs_delta"], csvrows)
            self.add(f"Reference: unpinned (`cpuset=none`), 4 threads. Change = 100 × (median_condition / median_reference − 1) with a "
                     f"percentile-bootstrap 95 % CI ({B_CI:,} resamples); Mann–Whitney U two-sided p with Holm correction across the "
                     "three comparisons to the reference within a phase; Cliff's δ with the Romano thresholds.\n")
            self.add(md_table(["Phase", "Condition", "Median change %", "Bootstrap 95 % CI", "MWU p", "Holm p", "Cliff's δ", "Magnitude"],
                              rows, ["l", "l", "r", "r", "r", "r", "r", "l"]))
            # telemetry
            rows = []
            for (gs, grp, t), rs in g.items():
                if t != "pp":
                    continue
                med = lambda key: float(np.nanmedian([d[key] for d in rs]))
                rows.append([grp, len(rs), fmt(med("mhz_active"), 0), fmt(med("tmax"), 1), fmt(med("temp_before"), 1),
                             fmt(med("idle_wait"), 1), fmt(max(d["idle_wait"] for d in rs), 1)])
            self.add("\n**Telemetry per placement** (per-invocation medians):\n")
            self.add(md_table(["Placement", "Invocations", "Active MHz", "Peak temp °C", "Pre-run temp °C", "Idle wait (s)", "Max idle wait (s)"],
                              rows))
            self.add("\nPinning with `taskset`/strict masks on the four physical cores does not change throughput relative to the OS "
                     "scheduler; the two-core SMT placement is the only condition that differs, with a higher active clock and "
                     "higher peak temperature.\n")
        if self.has("E2 affinity") and self.has("E3 pinning"):
            self.add("### 7.3 E2 vs. E3: the same SMT contrast in two sessions\n")
            e2 = self.key.get("e2_pp"), self.key.get("e2_tg")
            e3 = self.key.get("e3_smt_pp"), self.key.get("e3_smt_tg")
            rows = [["E2 (paired, 2026-11-27)", fmt(e2[0][0], 2, True), f"[{fmt(e2[0][1], 2, True)}, {fmt(e2[0][2], 2, True)}]",
                     fmt(e2[1][0], 2, True), f"[{fmt(e2[1][1], 2, True)}, {fmt(e2[1][2], 2, True)}]"],
                    ["E3 (randomized, 2026-11-28)", fmt(e3[0][0], 2, True), f"[{fmt(e3[0][1], 2, True)}, {fmt(e3[0][2], 2, True)}]",
                     fmt(e3[1][0], 2, True), f"[{fmt(e3[1][1], 2, True)}, {fmt(e3[1][2], 2, True)}]"]]
            self.add(md_table(["Session", "PP effect %", "PP 95 % CI", "TG effect %", "TG 95 % CI"], rows))
            self.add("\nThe sign and the phase pattern (PP down, TG up) replicate; the PP magnitude differs between sessions "
                     "(non-overlapping CIs). Section 9 shows that the physical-core baseline itself differs between the two "
                     "sessions, so the absolute effect size is session-dependent.\n")

    # -- 8. competing load --------------------------------------------------------------------
    def load(self):
        self.add("## 8. Competing load: oversubscription and headroom\n")
        for key, title, ref, desc in (
                ("E4 background load", "8.1 E4: 8 threads with 0/1/2 competing `yes` processes", "8t bg=0",
                 "1B Q4_K_M, 8 threads (all logical CPUs), 30 randomized repetitions per condition."),
                ("E5 headroom", "8.2 E5: leaving one logical CPU free", "4t bg=0",
                 "1B Q4_K_M, 4 and 7 threads with 0/1/2 and 0/1 competing processes, 20 randomized repetitions per condition.")):
            if not self.has(key):
                continue
            self.add(f"### {title}\n")
            self.add(desc + " Reference condition: **" + ref + "**.\n")
            g = self.groups[key]
            rows, csvrows = [], []
            for test in ("pp", "tg"):
                grps = [grp for (gs, grp, t) in g if t == test]
                get = lambda grp: [d["tok"] for (gs2, g2, t2), rs in g.items() if g2 == grp and t2 == test for d in rs]
                comps = [x for x in grps if x != ref]
                res = {c: contrast(get(ref), get(c), self.rng) for c in comps}
                adj = dict(zip(comps, holm([res[c]["p"] for c in comps])))
                for c in comps:
                    r = res[c]
                    sa, sr = self.stats[(key, c, test)], self.stats[(key, ref, test)]
                    rows.append([test.upper(), c, fmt(sa["median"]), fmt(r["pct"], 1, True), f"[{fmt(r['lo'], 1, True)}, {fmt(r['hi'], 1, True)}]",
                                 fmt(sr["median"] / sa["median"], 2) + "×" if sa["median"] < sr["median"] else "–",
                                 fp(r["p"]), fp(float(adj[c])), fmt(r["delta"], 2), fmt(sa["cv"], 1), fmt(sa["rcv"], 1)])
                    csvrows.append([key, test, c, ref, r["pct"], r["lo"], r["hi"], r["p"], float(adj[c]), r["delta"]])
                    self.key[f"{key[:2]}_{test}_{c}"] = (r["pct"], r["lo"], r["hi"], sr["median"] / sa["median"])
            self.add(md_table(["Phase", "Condition", "Median", "Change vs. reference %", "Bootstrap 95 % CI", "Slowdown",
                               "MWU p", "Holm p", "Cliff's δ", "CV %", "Robust CV %"], rows, ["l", "l"] + ["r"] * 9))
            # telemetry
            rows = []
            for (gs, grp, t), rs in g.items():
                if t != "pp":
                    continue
                med = lambda k: float(np.nanmedian([d[k] for d in rs]))
                rows.append([grp, len(rs), fmt(med("mhz_active"), 0), fmt(med("tmax"), 1), fmt(med("bg_busy"), 2),
                             fmt(max(d["idle_wait"] for d in rs), 1)])
            self.add("\n**Telemetry per condition** (invocation medians):\n")
            self.add(md_table(["Condition", "Invocations", "Active MHz", "Peak temp °C", "Pre-run system busy %", "Max idle wait (s)"], rows))
            self.add("\n`Pre-run system busy %` is measured before the competing processes start; it documents an idle machine at "
                     "run start, not the induced load.\n")
            self.tables[f"{key[:2].lower()}_contrasts"] = (["experiment", "test", "condition", "reference", "median_change_pct",
                                                           "ci95_low", "ci95_high", "mannwhitney_p", "holm_adjusted_p", "cliffs_delta"], csvrows)
        if self.has("E5 headroom"):
            g = self.groups["E5 headroom"]
            pairs = [("7t bg=0", "7t bg=1", "One competing process, 7 threads"),
                     ("4t bg=0", "4t bg=1", "One competing process, 4 threads"),
                     ("4t bg=0", "4t bg=2", "Two competing processes, 4 threads"),
                     ("4t bg=0", "7t bg=1", "7 threads + 1 process vs. quiet 4 threads"),
                     ("4t bg=1", "7t bg=1", "7 vs. 4 threads, both with 1 process"),
                     ("4t bg=0", "7t bg=0", "7 vs. 4 threads, quiet machine")]
            rows, csvrows = [], []
            for test in ("tg", "pp"):
                get = lambda grp: [d["tok"] for (gs, g2, t), rs in g.items() if g2 == grp and t == test for d in rs]
                res = [contrast(get(a), get(b), self.rng) for a, b, _ in pairs]
                adj = holm([r["p"] for r in res])
                for (a, b, label), r, ad in zip(pairs, res, adj):
                    rows.append([test.upper(), label, f"{a} → {b}", fmt(r["pct"], 1, True), f"[{fmt(r['lo'], 1, True)}, {fmt(r['hi'], 1, True)}]",
                                 fp(r["p"]), fp(float(ad)), fmt(r["delta"], 2)])
                    csvrows.append(["E5", test, a, b, r["pct"], r["lo"], r["hi"], r["p"], float(ad), r["delta"]])
                    self.key[f"e5h_{test}_{a}_{b}"] = (r["pct"], r["lo"], r["hi"])
            self.tables["e5_headroom_comparisons"] = (["experiment", "test", "reference", "condition", "median_change_pct", "ci95_low",
                                                       "ci95_high", "mannwhitney_p", "holm_adjusted_p", "cliffs_delta"], csvrows)
            self.add("### 8.3 E5 headroom comparisons\n")
            self.add("Change = 100 × (median of the second condition / median of the first − 1); Holm correction over the six comparisons "
                     "within a phase.\n")
            self.add(md_table(["Phase", "Question", "Comparison", "Median change %", "Bootstrap 95 % CI", "MWU p", "Holm p", "Cliff's δ"],
                              rows, ["l", "l", "l", "r", "r", "r", "r", "r"]))
            self.add("\nThe pattern is descriptive: TG with 7 threads and one competing process is close to the quiet 4-thread value, "
                     "while PP recovers only part of the loss. The mechanism (for example SMT-sibling sharing between a worker and "
                     "the competing process) is a hypothesis; the experiments do not pin the competing process to a CPU.\n")

    # -- 9. cross-session ---------------------------------------------------------------------
    def cross_session(self):
        self.add("## 9. Cross-session reproducibility of equivalent configurations\n")
        F = [
            ("1B Q4_K_M, 4 threads, unpinned, no competing process", [
                ("Stability clean", lambda d: True), ("Stability noisy", lambda d: True),
                ("A-clean", lambda d: d["model"] == "1B Q4_K_M" and d["threads"] == 4),
                ("E5 headroom", lambda d: d["threads"] == 4 and d["bg"] == 0)]),
            ("1B Q4_K_M, 7 threads, unpinned, no competing process", [
                ("E1-tail", lambda d: d["model"] == "1B Q4_K_M" and d["threads"] == 7),
                ("E5 headroom", lambda d: d["threads"] == 7 and d["bg"] == 0)]),
            ("1B Q4_K_M, 8 threads, unpinned, no competing process", [
                ("A-clean", lambda d: d["model"] == "1B Q4_K_M" and d["threads"] == 8),
                ("E1-tail", lambda d: d["model"] == "1B Q4_K_M" and d["threads"] == 8),
                ("E4 background load", lambda d: d["bg"] == 0)]),
            ("1B Q8_0, 4 threads, unpinned", [
                ("A-clean", lambda d: d["model"] == "1B Q8_0" and d["threads"] == 4),
                ("E3 pinning", lambda d: d["cpuset"] == "none")]),
            ("1B Q8_0, 4 threads, strict mask 0x0F (4 physical cores)", [
                ("E2 affinity", lambda d: d["cpuset"] == "0x0F"), ("E3 pinning", lambda d: d["cpuset"] == "0x0F")]),
            ("1B Q8_0, 4 threads, strict mask 0x33 (2 cores × SMT)", [
                ("E2 affinity", lambda d: d["cpuset"] == "0x33"), ("E3 pinning", lambda d: d["cpuset"] == "0x33")]),
            ("1B Q8_0, 8 threads, unpinned", [
                ("A-clean", lambda d: d["model"] == "1B Q8_0" and d["threads"] == 8),
                ("E1-tail", lambda d: d["model"] == "1B Q8_0" and d["threads"] == 8)]),
        ]
        csvrows = []
        spreads = []
        for title, members in F:
            rows = []
            items = []
            for ds, flt in members:
                if ds not in self.data:
                    continue
                rs = [d for d in self.data[ds] if flt(d)]
                if not rs:
                    continue
                start = min(d["ts"] for d in rs if d["ts"])
                pp = [d["tok"] for d in rs if d["test"] == "pp"]
                tg = [d["tok"] for d in rs if d["test"] == "tg"]
                items.append((start, ds, len(pp), np.median(pp), np.median(tg), 100 * np.std(pp, ddof=1) / np.mean(pp),
                              100 * np.std(tg, ddof=1) / np.mean(tg)))
            items.sort()
            if len(items) < 2:
                continue
            ref = items[0]
            for it in items:
                rows.append([it[1], it[0].strftime("%m-%d %H:%M"), it[2], fmt(float(it[3])), fmt(100 * (it[3] / ref[3] - 1), 1, True),
                             fmt(float(it[4])), fmt(100 * (it[4] / ref[4] - 1), 1, True), fmt(float(it[5])), fmt(float(it[6]))])
                csvrows.append([title, it[1], it[0], it[2], it[3], it[4], it[5], it[6]])
            quiet = [it for it in items if it[1] != "Stability noisy"]
            if len(quiet) >= 2:
                pps = [it[3] for it in quiet]
                tgs = [it[4] for it in quiet]
                spreads.append((title, 100 * (max(pps) / min(pps) - 1), 100 * (max(tgs) / min(tgs) - 1)))
            self.add(f"**{title}**\n")
            self.add(md_table(["Session", "Start", "n (per phase)", "PP median", "PP vs. first %", "TG median", "TG vs. first %",
                               "PP CV %", "TG CV %"], rows, ["l", "l", "r", "r", "r", "r", "r", "r", "r"]))
            self.add("")
        self.tables["cross_session"] = (["configuration", "session", "start", "n_per_phase", "pp_median", "tg_median", "pp_cv_pct",
                                         "tg_cv_pct"], csvrows)
        if spreads:
            self.key["session_spreads"] = spreads
            rows = [[t, fmt(a, 1), fmt(b, 1)] for t, a, b in spreads]
            self.add("**Largest-to-smallest session median, quiet sessions only (Firefox-open session excluded)**\n")
            self.add(md_table(["Configuration", "PP spread %", "TG spread %"], rows))
            self.add("\nWithin a session the CV is typically below about 1–2 %, while the same configuration measured in a different "
                     "session can differ by several percent to tens of percent. Absolute throughput must not be compared across "
                     "sessions without modelling the session (see `data/README.md`).\n")

    # -- 10. telemetry ------------------------------------------------------------------------
    def telemetry(self):
        self.add("## 10. Telemetry summary\n")
        rows, csvrows = [], []
        for name, fname, role in DATASETS:
            if name not in self.data:
                continue
            pp = [d for d in self.data[name] if d["test"] == "pp"]
            def stat(k):
                v = np.array([d[k] for d in pp], float)
                v = v[np.isfinite(v)]
                return (float(np.median(v)), float(np.percentile(v, 95)), float(v.max())) if v.size else (float("nan"),) * 3
            tb, tm, ld, bb, iw = stat("temp_before"), stat("tmax"), stat("load"), stat("bg_busy"), stat("idle_wait")
            rows.append([name, fmt(tb[0], 1), fmt(tm[0], 1) if np.isfinite(tm[0]) else fmt(stat("temp_after")[0], 1) + "*",
                         fmt(tm[2], 0) if np.isfinite(tm[2]) else fmt(stat("temp_after")[2], 0) + "*", fmt(ld[0], 2), fmt(bb[0], 2),
                         fmt(bb[2], 1), fmt(iw[0], 1), fmt(iw[2], 1)])
            csvrows.append([name, *tb, *tm, *ld, *bb, *iw])
        self.tables["telemetry_summary"] = (["dataset", "temp_before_median", "temp_before_p95", "temp_before_max", "tmax_median",
                                             "tmax_p95", "tmax_max", "loadavg_median", "loadavg_p95", "loadavg_max",
                                             "bg_busy_median", "bg_busy_p95", "bg_busy_max", "idle_wait_median", "idle_wait_p95",
                                             "idle_wait_max"], csvrows)
        self.add(md_table(["Dataset", "Pre-run temp median °C", "Peak temp median °C", "Peak temp max °C", "Load avg median",
                           "Pre-run busy % median", "Pre-run busy % max", "Idle wait median (s)", "Idle wait max (s)"], rows))
        self.add("\n`*` = peak-during-run temperature not recorded; post-run temperature shown instead. "
                 "Load average includes the previous benchmark invocation and is not a clean idle indicator.\n")

    # -- 11. repro ----------------------------------------------------------------------------
    def repro(self):
        self.add("## 11. Reproducibility information\n")
        self.add(f"- Script: `scripts/analysis/make_report.py`; seed {SEED}; bootstrap resamples: {B_CI:,} (CIs), {B_N:,} per n "
                 f"(empirical repetition counts), {B_E2:,} (E2 paired median).\n"
                 f"- Python {platform.python_version()}, NumPy {np.__version__}, SciPy {__import__('scipy').__version__}.\n"
                 "- All inputs are the immutable CSVs in `data/raw/`; their SHA-256 digests are listed in section 1 and in "
                 "`data/raw/SHA256SUMS`.\n"
                 "- Machine-readable versions of every table are in `analysis/report_tables/`.\n"
                 "- Re-run: `python3 scripts/analysis/make_report.py` (about a minute). The output is deterministic for fixed "
                 "library versions.\n")

    # -- headline -----------------------------------------------------------------------------
    def headline(self):
        k = self.key
        lines = []
        add = lines.append
        add("| Finding | Result | Where |")
        add("|---|---|---|")
        add(f"| Data | {k['total_rows']:,} observations, {k['total_inv']:,} invocations, {k['n_datasets']} datasets | §1 |")
        if "prim_groups" in k:
            add(f"| Repetitions for a ±5 % / ±2 % mean CI (plug-in, {k['prim_groups']} A-clean + E1 groups) | "
                f"max {k['prim_max5']} / max {k['prim_max2']}; {k['prim_at2']}/{k['prim_groups']} groups already within ±2 % at their observed n | §4.1 |")
        if "clean_groups" in k:
            add(f"| Quiet-machine variability ({k['clean_groups']} groups) | median CV {k['clean_median_cv']:.2f} %, "
                f"90th pct {k['clean_p90_cv']:.2f} %, median robust CV {k['clean_median_rcv']:.2f} % | §4.2 |")
        if "firstk" in k:
            f_ = k["firstk"]
            add(f"| Largest plug-in count with / without the first {f_['k']} A-clean invocations | "
                f"±2 %: {f_['all'][1]} → {f_['cut'][1]}; ±5 %: {f_['all'][0]} → {f_['cut'][0]} | §5.1 |")
        for ds in ("A-clean",):
            kk = f"bgflag_{ds}"
            if kk in k:
                a, n1, c, n2, p = k[kk]
                add(f"| A-clean invocations that began with background CPU activity ≥ {BG_FLAG:g} % | {a}/{n1} contain a low outlier "
                    f"vs. {c}/{n2} of the rest (Fisher p = {fp(p)}) | §5.2 |")
        if "noisy_pp" in k:
            c, n_, ch = k["noisy_pp"]
            c2, n2, ch2 = k["noisy_tg"]
            add(f"| Firefox open vs. clean (separate sessions, descriptive) | PP CV {c:.1f} % → {n_:.1f} %, median {ch:+.0f} %; "
                f"TG CV {c2:.1f} % → {n2:.1f} %, median {ch2:+.0f} % | §4.3 |")
        if "e2_pp" in k:
            a, b = k["e2_pp"], k["e2_tg"]
            add(f"| SMT placement (2 cores × 2 threads vs. 4 cores), E2 paired | PP {a[0]:+.1f} % [{a[1]:+.1f}, {a[2]:+.1f}], "
                f"TG {b[0]:+.1f} % [{b[1]:+.1f}, {b[2]:+.1f}]; same sign in {a[3]}/{a[4]} pairs (PP) | §7.1 |")
        if "e3_smt_pp" in k:
            a, b = k["e3_smt_pp"], k["e3_smt_tg"]
            add(f"| Same contrast, E3 randomized | PP {a[0]:+.1f} % [{a[1]:+.1f}, {a[2]:+.1f}], TG {b[0]:+.1f} % [{b[1]:+.1f}, {b[2]:+.1f}] | §7.2 |")
        pin = [(g_, k.get(f"e3_pp_{g_}"), k.get(f"e3_tg_{g_}")) for g_ in ("cpuset=0x0F", "cpuset=0-3")]
        if all(x[1] for x in pin):
            add("| Pinning on the 4 physical cores vs. unpinned (E3) | PP "
                + ", ".join(f"{g_.split('=')[1]} {a[0]:+.1f} %" for g_, a, b in pin) + "; TG "
                + ", ".join(f"{g_.split('=')[1]} {b[0]:+.1f} %" for g_, a, b in pin) + " | §7.2 |")
        e4 = [(c, k.get(f"E4_tg_{c}"), k.get(f"E4_pp_{c}")) for c in ("8t bg=1", "8t bg=2")]
        if all(x[1] for x in e4):
            add("| 8 threads with 1 / 2 competing processes (E4) | TG slowdown "
                + " / ".join(f"{x[1][3]:.1f}×" for x in e4) + "; PP change "
                + " / ".join(f"{x[2][0]:+.0f} %" for x in e4) + " | §8.1 |")
        if "e5h_tg_7t bg=0_7t bg=1" in k:
            def g5(t, a, b):
                v = k.get(f"e5h_{t}_{a}_{b}")
                return f"{v[0]:+.1f} %" if v else "–"
            add("| One competing process, TG: 4 threads / 7 threads (E5) | "
                f"{g5('tg', '4t bg=0', '4t bg=1')} / {g5('tg', '7t bg=0', '7t bg=1')} (7 threads + 1 process vs. quiet 4 threads: "
                f"{g5('tg', '4t bg=0', '7t bg=1')}) | §8.3 |")
            add("| One competing process, PP: 4 threads / 7 threads (E5) | "
                f"{g5('pp', '4t bg=0', '4t bg=1')} / {g5('pp', '7t bg=0', '7t bg=1')} | §8.3 |")
        if "session_spreads" in k:
            worst = max(k["session_spreads"], key=lambda x: x[1])
            add(f"| Same configuration, different quiet sessions | largest PP spread {worst[1]:.1f} % ({worst[0]}) | §9 |")
        return "\n".join(lines)


def update_block(path, name, text):
    if not path.exists():
        return False
    s = path.read_text()
    a, b = f"<!-- {name}:START -->", f"<!-- {name}:END -->"
    if a not in s or b not in s:
        return False
    head, rest = s.split(a, 1)
    _, tail = rest.split(b, 1)
    path.write_text(head + a + "\n" + text + "\n" + b + tail)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-readme", action="store_true", help="do not update the KEY_RESULTS block in README.md")
    ap.add_argument("--no-tables", action="store_true", help="do not write analysis/report_tables/*.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    data, cols = OrderedDict(), {}
    for name, fname, role in DATASETS:
        p = RAW / fname
        if p.exists():
            data[name], cols[name] = load_dataset(name, p)
    if not data:
        sys.exit("no raw CSVs found in " + str(RAW))

    R = Report(data, cols, rng)
    R.inventory()
    R.quality()
    R.descriptive()
    R.repetition_counts()
    R.sensitivity()
    R.time_structure()
    R.placement()
    R.load()
    R.cross_session()
    R.telemetry()
    R.repro()
    head = R.headline()

    intro = ["# Results report", "",
             "> Generated by `scripts/analysis/make_report.py` from the immutable CSVs in `data/raw/`. Do not edit by hand; "
             "re-run the script. Definitions are in [`METHODS.md`](METHODS.md); the experiments are described in "
             "[`EXPERIMENTS.md`](EXPERIMENTS.md).", "",
             "## 0. Headline numbers", "", head, "",
             "All intervals are 95 %. Nothing is excluded from any statistic; sensitivity analyses say so explicitly. "
             "One machine, one build, one model family: do not generalize beyond this setting.", ""]
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text("\n".join(intro + R.md) + "\n")
    if not args.no_tables:
        for tname, (header, rows) in R.tables.items():
            write_csv(TABLES / f"{tname}.csv", header, rows)
    updated = False if args.no_readme else update_block(README, "KEY_RESULTS", head)
    print(f"wrote {RESULTS.relative_to(ROOT)} ({RESULTS.stat().st_size / 1024:.0f} KB); "
          f"{0 if args.no_tables else len(R.tables)} tables; README block {'updated' if updated else 'untouched'}")


if __name__ == "__main__":
    main()
