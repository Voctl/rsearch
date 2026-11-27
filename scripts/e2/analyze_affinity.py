#!/usr/bin/env python3
"""Paired analysis for E2: CPU placement (4 physical cores vs 2 cores + SMT).

Reads the long-format CSV produced by affinity_bench.py (one row per
invocation x test) and reports:

  * per-condition descriptive statistics (median, mean, CV, 95% CI of median)
  * paired within-rep comparison (physical_4cores vs smt_2cores)
  * Wilcoxon signed-rank test (normal approximation, tie-corrected)
  * exact sign test
  * drift / thermal sanity checks

Only numpy is required.
"""
import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

PHYS = "physical_4cores"
SMT = "smt_2cores"


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            r["rep"] = int(r["rep"])
            r["order"] = int(r["order"])
            r["tok_s"] = float(r["tok_s"])
            r["temp_before_c"] = float(r["temp_before_c"]) if r["temp_before_c"] else float("nan")
            r["temp_after_c"] = float(r["temp_after_c"]) if r["temp_after_c"] else float("nan")
            rows.append(r)
    return rows


def median_ci(x, rng, iters=20000):
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(x), size=(iters, len(x)))
    meds = np.median(x[idx], axis=1)
    return (float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)))


def describe(x, rng):
    x = np.asarray(x, dtype=float)
    n = len(x)
    med = float(np.median(x))
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else float("nan")
    lo, hi = median_ci(x, rng)
    return {
        "n": n,
        "median": med,
        "mean": mean,
        "sd": sd,
        "cv": 100.0 * sd / mean if mean else float("nan"),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "ci_lo": lo,
        "ci_hi": hi,
    }


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def wilcoxon_signed_rank(d):
    """Two-sided Wilcoxon signed-rank p-value, normal approximation with tie
    correction. Zeros are dropped (Wilcoxon's original convention)."""
    d = np.asarray([v for v in d if v != 0], dtype=float)
    n = len(d)
    if n < 5:
        return float("nan"), n
    order = np.argsort(np.abs(d))
    abs_sorted = np.abs(d)[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs_sorted[j + 1] == abs_sorted[i]:
            j += 1
        avg = (i + j + 2) / 2.0  # ranks are 1-based
        ranks[order[i:j + 1]] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    w_plus = float(np.sum(ranks[d > 0]))
    mu = n * (n + 1) / 4.0
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0)
    if sigma == 0:
        return float("nan"), n
    z = (w_plus - mu) / sigma
    return 2.0 * norm_sf(abs(z)), n


def sign_test(d):
    """Exact two-sided binomial sign test."""
    pos = sum(1 for v in d if v > 0)
    neg = sum(1 for v in d if v < 0)
    n = pos + neg
    if n == 0:
        return float("nan")
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def fmt_p(p):
    if p != p:
        return "n/a"
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)

    rows = load(a.csv)
    if not rows:
        raise SystemExit("empty CSV")

    # ---------------- integrity checks ----------------
    problems = []
    cells = defaultdict(list)
    for r in rows:
        cells[(r["rep"], r["placement"], r["test"])].append(r)
    dupes = {k: len(v) for k, v in cells.items() if len(v) > 1}
    if dupes:
        problems.append(f"duplicate (rep,placement,test) cells: {list(dupes)[:5]}")
    for r in rows:
        if r["placement"] == PHYS and r["cpu_mask"] != "0x0F":
            problems.append(f"rep {r['rep']}: {PHYS} has mask {r['cpu_mask']}")
        if r["placement"] == SMT and r["cpu_mask"] != "0x33":
            problems.append(f"rep {r['rep']}: {SMT} has mask {r['cpu_mask']}")
        if r["cpu_strict"] not in ("True", "true", "1"):
            problems.append(f"rep {r['rep']}: cpu_strict={r['cpu_strict']}")
    reps = sorted({r["rep"] for r in rows})
    expected_reps = list(range(1, max(reps) + 1)) if reps else []
    missing = sorted(set(expected_reps) - set(reps))

    print("=" * 78)
    print(f"FILE: {a.csv}")
    print(f"rows={len(rows)}  reps={len(reps)}  conditions={sorted({r['placement'] for r in rows})}")
    print(f"models={sorted({r['model'] for r in rows})}  threads={sorted({r['threads'] for r in rows})}")
    print(f"governor={sorted({r['governor'] for r in rows})}  no_turbo={sorted({r['no_turbo'] for r in rows})}")
    print("INTEGRITY: " + ("OK" if not problems and not missing else "PROBLEMS"))
    if missing:
        print(f"  missing reps: {missing}")
    for p in problems[:10]:
        print(f"  ! {p}")
    if len(problems) > 10:
        print(f"  ! ... {len(problems) - 10} more")

    # ---------------- descriptive stats ----------------
    values = defaultdict(dict)  # (placement,test) -> rep -> tok_s
    for r in rows:
        values[(r["placement"], r["test"])][r["rep"]] = r["tok_s"]

    print()
    print("-" * 78)
    print("DESCRIPTIVE STATISTICS (tok/s)")
    print("-" * 78)
    print(f"{'placement':16s} {'test':4s} {'n':>3s} {'median':>9s} {'mean':>9s} "
          f"{'sd':>7s} {'CV%':>6s} {'min':>8s} {'max':>8s}  95% CI of median")
    stats = {}
    for placement in (PHYS, SMT):
        for test in ("pp", "tg"):
            v = values[(placement, test)]
            if not v:
                continue
            d = describe(list(v.values()), nrng)
            stats[(placement, test)] = d
            print(f"{placement:16s} {test:4s} {d['n']:3d} {d['median']:9.2f} {d['mean']:9.2f} "
                  f"{d['sd']:7.2f} {d['cv']:6.2f} {d['min']:8.2f} {d['max']:8.2f}  "
                  f"[{d['ci_lo']:.2f}, {d['ci_hi']:.2f}]")

    # ---------------- paired comparison ----------------
    print()
    print("-" * 78)
    print(f"PAIRED COMPARISON: {SMT} vs {PHYS} (same rep, order randomized)")
    print("-" * 78)
    for test in ("pp", "tg"):
        vp = values[(PHYS, test)]
        vs = values[(SMT, test)]
        common = sorted(set(vp) & set(vs))
        if len(common) < 2:
            continue
        phys = np.array([vp[r] for r in common], dtype=float)
        smt = np.array([vs[r] for r in common], dtype=float)
        diff = smt - phys
        pct = 100.0 * diff / phys
        ratio = smt / phys

        pct_ci = median_ci(pct, nrng)
        ratio_ci = median_ci(ratio, nrng)
        w_p, w_n = wilcoxon_signed_rank(diff)
        s_p = sign_test(diff)

        print(f"\nTEST = {test.upper()}  (n_pairs={len(common)})")
        print(f"  median {PHYS:16s} = {np.median(phys):8.2f} tok/s")
        print(f"  median {SMT:16s} = {np.median(smt):8.2f} tok/s")
        print(f"  median paired change     = {np.median(pct):+7.2f} %   "
              f"95% CI [{pct_ci[0]:+.2f}, {pct_ci[1]:+.2f}]")
        print(f"  median paired ratio      = {np.median(ratio):.4f}x  "
              f"95% CI [{ratio_ci[0]:.4f}, {ratio_ci[1]:.4f}]")
        print(f"  mean paired change       = {np.mean(pct):+7.2f} %  (sd {np.std(pct, ddof=1):.2f})")
        print(f"  SMT faster in {int(np.sum(diff > 0))}/{len(common)} pairs, "
              f"slower in {int(np.sum(diff < 0))}, ties {int(np.sum(diff == 0))}")
        print(f"  Wilcoxon signed-rank     p = {fmt_p(w_p)}  (n_used={w_n})")
        print(f"  exact sign test          p = {fmt_p(s_p)}")
        sig = "SIGNIFICANT" if (w_p == w_p and w_p < 0.05) else "not significant"
        print(f"  -> at alpha=0.05: {sig}")

    # ---------------- drift / thermal sanity ----------------
    print()
    print("-" * 78)
    print("DRIFT & THERMAL CHECKS (pooled per placement/test)")
    print("-" * 78)
    for placement in (PHYS, SMT):
        for test in ("pp", "tg"):
            v = values[(placement, test)]
            if len(v) < 3:
                continue
            keys = sorted(v)
            y = np.array([v[k] for k in keys], dtype=float)
            x = np.array(keys, dtype=float)
            half = len(y) // 2
            temps = [r["temp_before_c"] for r in rows
                     if r["placement"] == placement and r["test"] == test]
            temps = [t for t in temps if t == t]
            print(f"  {placement:16s} {test:4s}  r(rep, tok/s) = {pearson(x, y):+.3f}   "
                  f"median first-half = {np.median(y[:half]):7.2f}  "
                  f"second-half = {np.median(y[half:]):7.2f}   "
                  f"mean temp_before = {np.mean(temps):5.1f} C" if temps else "")

    # temperature-vs-speed correlation using per-invocation rows
    for test in ("pp", "tg"):
        sub = [r for r in rows if r["test"] == test and r["temp_before_c"] == r["temp_before_c"]]
        if len(sub) > 5:
            print(f"  all rows {test}: r(temp_before, tok/s) = "
                  f"{pearson([r['temp_before_c'] for r in sub], [r['tok_s'] for r in sub]):+.3f}")

    # ---------------- verdict ----------------
    print()
    print("=" * 78)
    if all((PHYS, t) in stats and (SMT, t) in stats for t in ("pp", "tg")):
        pp_ratio = stats[(SMT, "pp")]["median"] / stats[(PHYS, "pp")]["median"]
        tg_ratio = stats[(SMT, "tg")]["median"] / stats[(PHYS, "tg")]["median"]
        print("MEDIAN RATIOS (smt_2cores / physical_4cores):")
        print(f"  prompt processing : {pp_ratio:.3f}x  ({(pp_ratio - 1) * 100:+.1f}%)")
        print(f"  token generation  : {tg_ratio:.3f}x  ({(tg_ratio - 1) * 100:+.1f}%)")
    print("=" * 78)


if __name__ == "__main__":
    main()
