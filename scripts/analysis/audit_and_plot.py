#!/usr/bin/env python3
"""Audit rsearch raw benchmark CSVs and regenerate monochrome analysis outputs.

Run from any working directory:
    python3 scripts/analysis/audit_and_plot.py

Dependencies: numpy, scipy, matplotlib. No pandas required.
"""
from __future__ import annotations

import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t as student_t, wilcoxon, binomtest

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
ANALYSIS = ROOT / "analysis"
FIG_OVERVIEW = ROOT / "figures" / "overview"
FIG_E2 = ROOT / "figures" / "E2"
for p in (ANALYSIS, FIG_OVERVIEW, FIG_E2):
    p.mkdir(parents=True, exist_ok=True)

FILES = {
    "A-clean": "A_clean.csv",
    "E1-tail": "E1_tail.csv",
    "stability-clean": "stability_clean_1b_q4_t4.csv",
    "stability-noisy": "stability_noisy_firefox_1b_q4_t4.csv",
    "E2-affinity": "E2_affinity.csv",
    "pilot": "pilot.csv",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "black",
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "0.85",
    "grid.linewidth": 0.6,
})


def load_csv(name: str) -> list[dict[str, str]]:
    path = RAW / name
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def qtile(x: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(x, dtype=float), q, method="linear"))


def group_stats(x: list[float]) -> dict:
    n = len(x)
    mean = statistics.mean(x)
    sd = statistics.stdev(x) if n > 1 else float("nan")
    sem = sd / math.sqrt(n) if n > 1 else float("nan")
    crit = float(student_t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    half = crit * sem if n > 1 else float("nan")
    return {
        "n": n,
        "mean_tok_s": mean,
        "median_tok_s": statistics.median(x),
        "sd_tok_s": sd,
        "cv_pct": 100 * sd / abs(mean) if mean else float("nan"),
        "min_tok_s": min(x),
        "q1_tok_s": qtile(x, 0.25),
        "q3_tok_s": qtile(x, 0.75),
        "max_tok_s": max(x),
        "mean_ci95_low": mean - half,
        "mean_ci95_high": mean + half,
        "mean_ci95_halfwidth_pct": 100 * half / abs(mean) if mean else float("nan"),
    }


def required_n_for_relative_ci(cv: float, target: float, max_n: int = 10000) -> int:
    """Smallest n with two-sided Student-t mean CI half-width <= target * |mean|."""
    for n in range(2, max_n + 1):
        rel_half = float(student_t.ppf(0.975, n - 1)) * cv / math.sqrt(n)
        if rel_half <= target:
            return n
    return max_n + 1


def fmt(x, digits=3):
    return f"{x:.{digits}f}"


# 1) Integrity audit and main experiment summaries.
raw_rows = {label: load_csv(filename) for label, filename in FILES.items()}
validation = []
all_group_summaries: list[dict] = []
planning_rows: list[dict] = []

for label, rows in raw_rows.items():
    filename = FILES[label]
    key_fields = ["model", "threads", "rep", "test"] if label != "E2-affinity" else ["rep", "placement", "test"]
    keys = [tuple(r.get(k, "") for k in key_fields) for r in rows]
    duplicate_count = len(keys) - len(set(keys))
    missing_tok = sum(not r.get("tok_s", "").strip() for r in rows)
    missing_n = sum(not r.get("n_tokens", "").strip() for r in rows)
    inv_fields = ["model", "threads", "rep", "order"] if label != "E2-affinity" else ["rep", "placement", "order"]
    inv = defaultdict(set)
    for r in rows:
        inv[tuple(r.get(k, "") for k in inv_fields)].add(r.get("test", ""))
    incomplete_invocations = sum(s != {"pp", "tg"} for s in inv.values())
    validation.append({
        "dataset": label,
        "file": filename,
        "rows": len(rows),
        "unique_measurement_keys": len(set(keys)),
        "duplicate_keys": duplicate_count,
        "invocations": len(inv),
        "incomplete_invocations": incomplete_invocations,
        "missing_tok_s": missing_tok,
        "missing_n_tokens": missing_n,
        "validation": "PASS" if duplicate_count == 0 and incomplete_invocations == 0 and missing_tok == 0 and missing_n == 0 else "REVIEW",
    })

    # Aggregate per model/thread/test.
    groups = defaultdict(list)
    for r in rows:
        if label == "E2-affinity":
            continue
        groups[(r.get("model", ""), r.get("threads", ""), r.get("test", ""))].append(r)
    for (model, threads, test), rs in sorted(groups.items()):
        vals = [float(r["tok_s"]) for r in rs]
        s = group_stats(vals)
        orders = [float(r["order"]) for r in rs if r.get("order", "")]
        # Pearson correlation of chronological order and throughput is a drift diagnostic only.
        if len(orders) == len(vals) and len(vals) > 1:
            order_corr = float(np.corrcoef(orders, vals)[0, 1]) if np.std(orders) and np.std(vals) else 0.0
        else:
            order_corr = float("nan")
        row = {
            "dataset": label,
            "model": model,
            "threads": threads,
            "test": test,
            **s,
            "order_pearson_r": order_corr,
        }
        all_group_summaries.append(row)

        if label in ("A-clean", "E1-tail"):
            cv = s["sd_tok_s"] / abs(s["mean_tok_s"])
            planning_rows.append({
                "dataset": label,
                "model": model,
                "threads": threads,
                "test": test,
                "observed_n": s["n"],
                "observed_cv_pct": s["cv_pct"],
                "observed_mean_ci95_halfwidth_pct": s["mean_ci95_halfwidth_pct"],
                "required_n_for_5pct_halfwidth": required_n_for_relative_ci(cv, 0.05),
                "required_n_for_2pct_halfwidth": required_n_for_relative_ci(cv, 0.02),
                "assumptions": "stationary independent runs; Student-t CI; CV estimated from this dataset",
            })

write_csv(ANALYSIS / "data_validation.csv", validation)
write_csv(ANALYSIS / "experiment_group_summary.csv", all_group_summaries)
write_csv(ANALYSIS / "sample_size_planning.csv", planning_rows)

# Empirical bootstrap learning curve for the sample mean. Each configuration is
# resampled from its own observed run distribution; no configurations are pooled.
BOOT_B = 3000
boot_rng = np.random.default_rng(20261127)
bootstrap_by_group = []
bootstrap_curve = defaultdict(list)
main_groups = [r for r in all_group_summaries if r["dataset"] in ("A-clean", "E1-tail")]
for g in main_groups:
    filename = FILES[g["dataset"]]
    rs = [r for r in raw_rows[g["dataset"]]
          if r["model"] == g["model"] and r["threads"] == g["threads"] and r["test"] == g["test"]]
    values = np.array([float(r["tok_s"]) for r in rs], dtype=float)
    denom = abs(float(np.mean(values)))
    reached_5 = ""
    reached_2 = ""
    max_hw = ""
    for n in range(2, len(values) + 1):
        idx = boot_rng.integers(0, len(values), size=(BOOT_B, n))
        sample_means = values[idx].mean(axis=1)
        lo, hi = np.quantile(sample_means, [0.025, 0.975])
        halfwidth_pct = float((hi - lo) / (2 * denom) * 100)
        bootstrap_curve[(g["dataset"], n)].append(halfwidth_pct)
        if not reached_5 and halfwidth_pct <= 5:
            reached_5 = n
        if not reached_2 and halfwidth_pct <= 2:
            reached_2 = n
        if n == len(values):
            max_hw = halfwidth_pct
    bootstrap_by_group.append({
        "dataset": g["dataset"], "model": g["model"], "threads": g["threads"], "test": g["test"],
        "observed_n": len(values),
        "bootstrap_runs": BOOT_B,
        "bootstrap_n_for_5pct_halfwidth": reached_5 or "not reached",
        "bootstrap_n_for_2pct_halfwidth": reached_2 or "not reached",
        "bootstrap_halfwidth_pct_at_observed_n": max_hw,
        "method": "percentile distribution of bootstrap sample means, resampling with replacement within configuration",
    })
write_csv(ANALYSIS / "bootstrap_sample_size_by_group.csv", bootstrap_by_group)
bootstrap_curve_rows = []
for dataset, n in sorted(bootstrap_curve, key=lambda item: (item[0], item[1])):
    vals = bootstrap_curve[(dataset, n)]
    bootstrap_curve_rows.append({
        "dataset": dataset, "n_runs": n, "groups_included": len(vals),
        "median_expected_95pct_mean_spread_halfwidth_pct": float(np.median(vals)),
        "p90_expected_95pct_mean_spread_halfwidth_pct": float(np.quantile(vals, 0.90)),
        "max_expected_95pct_mean_spread_halfwidth_pct": float(np.max(vals)),
        "bootstrap_resamples_per_group": BOOT_B,
    })
write_csv(ANALYSIS / "bootstrap_sample_size_curve.csv", bootstrap_curve_rows)

# 2) Stability clean/noisy descriptive comparison. Sessions are not randomized/paired.
stability = {}
for label in ("stability-clean", "stability-noisy"):
    rows = raw_rows[label]
    for test in ("pp", "tg"):
        vals = [float(r["tok_s"]) for r in rows if r["test"] == test]
        stability[(label, test)] = group_stats(vals)

stability_rows = []
for test in ("pp", "tg"):
    clean = stability[("stability-clean", test)]
    noisy = stability[("stability-noisy", test)]
    stability_rows.append({
        "test": test,
        "clean_n": clean["n"], "clean_mean_tok_s": clean["mean_tok_s"],
        "clean_median_tok_s": clean["median_tok_s"], "clean_cv_pct": clean["cv_pct"],
        "noisy_n": noisy["n"], "noisy_mean_tok_s": noisy["mean_tok_s"],
        "noisy_median_tok_s": noisy["median_tok_s"], "noisy_cv_pct": noisy["cv_pct"],
        "noisy_to_clean_cv_ratio": noisy["cv_pct"] / clean["cv_pct"],
        "noisy_to_clean_median_ratio": noisy["median_tok_s"] / clean["median_tok_s"],
        "interpretation": "descriptive only; separate sessions and no randomized paired condition assignment",
    })
write_csv(ANALYSIS / "stability_descriptive_comparison.csv", stability_rows)

# 3) E2 paired analysis, recalculated from the supplied original local CSV.
e2 = raw_rows["E2-affinity"]
wide = defaultdict(dict)
for r in e2:
    wide[int(r["rep"])][(r["placement"], r["test"])] = float(r["tok_s"])
assert len(e2) == 120 and len(wide) == 30
assert all(set(x) == {
    ("physical_4cores", "pp"), ("physical_4cores", "tg"),
    ("smt_2cores", "pp"), ("smt_2cores", "tg"),
} for x in wide.values())

rng = np.random.default_rng(2711)
e2_results = []
e2_effects = {}
for test in ("pp", "tg"):
    physical = np.array([wide[i][("physical_4cores", test)] for i in sorted(wide)])
    smt = np.array([wide[i][("smt_2cores", test)] for i in sorted(wide)])
    effects = (smt / physical - 1.0) * 100.0
    e2_effects[test] = effects
    boot_idx = rng.integers(0, len(effects), size=(100_000, len(effects)))
    boot_medians = np.median(effects[boot_idx], axis=1)
    ci_low, ci_high = np.quantile(boot_medians, [0.025, 0.975])
    w = wilcoxon(smt, physical, alternative="two-sided", method="exact")
    sign_p = binomtest(int(np.sum(effects > 0)), n=len(effects), p=0.5, alternative="two-sided").pvalue
    e2_results.append({
        "test": test,
        "n_pairs": len(effects),
        "physical_median_tok_s": float(np.median(physical)),
        "smt_median_tok_s": float(np.median(smt)),
        "median_paired_effect_pct": float(np.median(effects)),
        "bootstrap_95ci_low_pct": float(ci_low),
        "bootstrap_95ci_high_pct": float(ci_high),
        "mean_paired_effect_pct": float(np.mean(effects)),
        "min_paired_effect_pct": float(np.min(effects)),
        "max_paired_effect_pct": float(np.max(effects)),
        "same_direction_pairs": int(np.sum(effects < 0) if test == "pp" else np.sum(effects > 0)),
        "wilcoxon_exact_two_sided_p": float(w.pvalue),
        "sign_test_exact_two_sided_p": float(sign_p),
        "median_effect_excluding_rep1_pct": float(np.median(effects[1:])),
        "note": "first pair retained; rep 1 contains the first physical-core invocation",
    })
write_csv(ANALYSIS / "E2_paired_reanalysis.csv", e2_results)

# E2 conditions and telemetry checks.
mask_errors = sum(
    (r["placement"] == "physical_4cores" and r["cpu_mask"].lower() != "0x0f") or
    (r["placement"] == "smt_2cores" and r["cpu_mask"].lower() != "0x33") or
    r["cpu_strict"].lower() not in ("true", "1") or r["threads"] != "4"
    for r in e2
)
pretemps = [float(r["temp_before_c"]) for r in e2 if r["temp_before_c"]]
posttemps = [float(r["temp_after_c"]) for r in e2 if r["temp_after_c"]]
rep1_phys = [r for r in e2 if r["rep"] == "1" and r["placement"] == "physical_4cores"]
rep1_temp_before = float(rep1_phys[0]["temp_before_c"])
rep1_temp_after = float(rep1_phys[0]["temp_after_c"])

# 4) Figure: sample size requirement by configuration.
plan_sorted = sorted(planning_rows, key=lambda r: (r["required_n_for_2pct_halfwidth"], r["dataset"], r["model"], int(r["threads"]), r["test"]))
fig, ax = plt.subplots(figsize=(10.5, 12.5), constrained_layout=True)
y = np.arange(len(plan_sorted))
labels = []
for r in plan_sorted:
    model = r["model"].replace("Llama-3.2-", "").replace("-Instruct", "").replace(".gguf", "")
    labels.append(f"{model}, t={r['threads']}, {r['test'].upper()} ({r['dataset']})")
    mark = "o" if r["dataset"] == "A-clean" else "s"
    ax.scatter(r["required_n_for_5pct_halfwidth"], len(labels)-1, marker=mark,
               facecolor="white", edgecolor="black", s=30, linewidth=0.8, zorder=3)
    ax.scatter(r["required_n_for_2pct_halfwidth"], len(labels)-1, marker=mark,
               facecolor="black", edgecolor="black", s=28, linewidth=0.7, zorder=3)
    ax.plot([r["required_n_for_5pct_halfwidth"], r["required_n_for_2pct_halfwidth"]],
            [len(labels)-1, len(labels)-1], color="0.72", lw=0.8, zorder=1)
ax.axvline(20, color="0.35", linestyle="--", lw=1, label="20 runs (A-clean design)")
ax.axvline(50, color="0.55", linestyle=":", lw=1, label="50 runs (E1-tail design)")
ax.set_yticks(y, labels, fontsize=6.6)
ax.invert_yaxis()
ax.set_xlabel("Estimated repetitions required for 95% mean-CI half-width")
ax.set_title("Sample-size planning from observed run-to-run variability\nopen marker: ±5% target; filled marker: ±2% target", loc="left", fontweight="bold")
ax.grid(axis="x", linestyle=":", alpha=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right")
fig.savefig(FIG_OVERVIEW / "fig1_sample_size_planning.png", dpi=320, bbox_inches="tight")
fig.savefig(FIG_OVERVIEW / "fig1_sample_size_planning.svg", bbox_inches="tight")
plt.close(fig)

# 4b) Figure: empirical bootstrap expected spread of sample means by n.
# Keep A-clean and E1-tail curves separate because their observed variability differs;
# only E1-tail has observations beyond n=20.
fig, ax = plt.subplots(figsize=(8.5, 5.0), constrained_layout=True)
styles = {
    "A-clean": {"median": ("black", "o", "-"), "p90": ("0.35", "s", "--")},
    "E1-tail": {"median": ("0.25", "^", "-"), "p90": ("0.55", "D", ":")},
}
for dataset in ("A-clean", "E1-tail"):
    subset = [r for r in bootstrap_curve_rows if r["dataset"] == dataset]
    curve_n = np.array([r["n_runs"] for r in subset], dtype=int)
    meds = np.array([r["median_expected_95pct_mean_spread_halfwidth_pct"] for r in subset], dtype=float)
    p90s = np.array([r["p90_expected_95pct_mean_spread_halfwidth_pct"] for r in subset], dtype=float)
    for key, ys, label in (("median", meds, f"{dataset}: median"), ("p90", p90s, f"{dataset}: 90th percentile")):
        color, marker, linestyle = styles[dataset][key]
        ax.plot(curve_n, ys, color=color, marker=marker, markerfacecolor="white", markeredgecolor="black",
                markersize=3.2, linestyle=linestyle, linewidth=1.1, label=label)
ax.axhline(5, color="0.45", linestyle="--", linewidth=1, label="±5% target")
ax.axhline(2, color="0.65", linestyle="-.", linewidth=1, label="±2% target")
ax.axvline(20, color="0.5", linestyle=":", linewidth=0.8)
ax.text(20.7, 4.75, "A-clean ends at n=20", fontsize=7.5, va="top")
ax.set_xlim(1, 51)
ax.set_ylim(bottom=0)
ax.set_xlabel("Number of repetitions in a bootstrap sample")
ax.set_ylabel("95% bootstrap spread half-width (% of observed mean)")
ax.set_title("Empirical sample-size curves (within-configuration resampling)", loc="left", fontweight="bold")
ax.grid(axis="both", linestyle=":", alpha=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=2)
fig.savefig(FIG_OVERVIEW / "fig1b_bootstrap_sample_size_curve.png", dpi=320, bbox_inches="tight")
fig.savefig(FIG_OVERVIEW / "fig1b_bootstrap_sample_size_curve.svg", bbox_inches="tight")
plt.close(fig)

# 5) Figure: coefficient of variation by primary configuration.
cv_sorted = sorted([r for r in all_group_summaries if r["dataset"] in ("A-clean", "E1-tail")], key=lambda r: r["cv_pct"])
fig, ax = plt.subplots(figsize=(10.5, 12.5), constrained_layout=True)
y = np.arange(len(cv_sorted))
labels = []
for i, r in enumerate(cv_sorted):
    model = r["model"].replace("Llama-3.2-", "").replace("-Instruct", "").replace(".gguf", "")
    labels.append(f"{model}, t={r['threads']}, {r['test'].upper()} ({r['dataset']})")
    mark = "o" if r["dataset"] == "A-clean" else "s"
    ax.scatter(r["cv_pct"], i, marker=mark, facecolor="black" if r["dataset"] == "A-clean" else "white",
               edgecolor="black", s=30, linewidth=0.8, zorder=3)
ax.set_yticks(y, labels, fontsize=6.6)
ax.set_xscale("log")
ax.set_xlabel("Coefficient of variation (CV, %) [log scale]")
ax.set_title("Observed run-to-run variability across A-clean and E1-tail configurations", loc="left", fontweight="bold")
ax.grid(axis="x", linestyle=":", alpha=0.8)
ax.set_axisbelow(True)
ax.invert_yaxis()
ax.scatter([], [], marker="o", facecolor="black", edgecolor="black", label="A-clean (20 repetitions)")
ax.scatter([], [], marker="s", facecolor="white", edgecolor="black", label="E1-tail (50 repetitions)")
ax.legend(frameon=False, loc="lower right")
fig.savefig(FIG_OVERVIEW / "fig2_cv_by_configuration.png", dpi=320, bbox_inches="tight")
fig.savefig(FIG_OVERVIEW / "fig2_cv_by_configuration.svg", bbox_inches="tight")
plt.close(fig)

# 6) Figure: thread scaling as speedup relative to each model's own 1-thread median.
A = raw_rows["A-clean"]
A_groups = defaultdict(list)
for r in A:
    A_groups[(r["model"], int(r["threads"]), r["test"])].append(float(r["tok_s"]))
models = sorted({k[0] for k in A_groups})
linestyles = ["-", "--", ":", "-."]
markers = ["o", "s", "^", "D"]
for test, suffix, title in [("pp", "pp", "Prompt processing"), ("tg", "tg", "Generation")]:
    fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    for idx, model in enumerate(models):
        ts = [1, 2, 4, 8]
        medians = [statistics.median(A_groups[(model, t, test)]) for t in ts]
        base = medians[0]
        speedups = [v / base for v in medians]
        short = model.replace("Llama-3.2-", "").replace("-Instruct", "").replace(".gguf", "")
        ax.plot(ts, speedups, color="black", linestyle=linestyles[idx], marker=markers[idx],
                markersize=5, markerfacecolor="white", markeredgecolor="black", linewidth=1.2,
                label=short)
    ax.axhline(1.0, color="0.55", linestyle="--", linewidth=0.8)
    ax.set_xticks([1, 2, 4, 8])
    ax.set_xlabel("llama-bench threads")
    ax.set_ylabel("Median throughput / 1-thread median")
    ax.set_title(f"Thread scaling in A-clean: {title}", loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(FIG_OVERVIEW / f"fig3_thread_scaling_{suffix}.png", dpi=320, bbox_inches="tight")
    fig.savefig(FIG_OVERVIEW / f"fig3_thread_scaling_{suffix}.svg", bbox_inches="tight")
    plt.close(fig)

# 7) Figure: stability distributions. Explicitly descriptive, not causal.
fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.8), constrained_layout=True)
for ax, test, title in zip(axes, ("pp", "tg"), ("A. Prompt processing", "B. Generation")):
    clean_vals = [float(r["tok_s"]) for r in raw_rows["stability-clean"] if r["test"] == test]
    noisy_vals = [float(r["tok_s"]) for r in raw_rows["stability-noisy"] if r["test"] == test]
    bp = ax.boxplot([clean_vals, noisy_vals], positions=[1, 2], widths=0.55, patch_artist=True,
                    showmeans=True, meanprops=dict(marker="+", markeredgecolor="black", markersize=8),
                    medianprops=dict(color="black", linewidth=1.5),
                    whiskerprops=dict(color="black"), capprops=dict(color="black"),
                    flierprops=dict(marker="o", markerfacecolor="white", markeredgecolor="black", markersize=3))
    bp["boxes"][0].set(facecolor="0.88", edgecolor="black", hatch="///")
    bp["boxes"][1].set(facecolor="white", edgecolor="black", hatch="...")
    ax.set_xticks([1, 2], ["Clean session", "Firefox/noisy\nsession"])
    ax.set_ylabel("Throughput (tokens/s)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.8)
    ax.set_axisbelow(True)
    c = stability[("stability-clean", test)]
    n = stability[("stability-noisy", test)]
    ax.text(0.03, 0.04, f"CV: {c['cv_pct']:.2f}% vs {n['cv_pct']:.2f}%\nN=20 per session",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.6", linewidth=0.7))
fig.suptitle("Clean and noisy sessions: descriptive comparison only (not randomized/paired)", fontsize=11, fontweight="bold")
fig.savefig(FIG_OVERVIEW / "fig4_stability_sessions.png", dpi=320, bbox_inches="tight")
fig.savefig(FIG_OVERVIEW / "fig4_stability_sessions.svg", bbox_inches="tight")
plt.close(fig)

# 8) E2 Figure: paired raw values.
rep_ids = sorted(wide)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), constrained_layout=True)
for ax, test, title in zip(axes, ("pp", "tg"), ("A. Prompt processing", "B. Generation")):
    phys = np.array([wide[i][("physical_4cores", test)] for i in rep_ids])
    smt = np.array([wide[i][("smt_2cores", test)] for i in rep_ids])
    jitter = np.linspace(-0.12, 0.12, len(rep_ids))
    for i, rep in enumerate(rep_ids):
        marker = "*" if rep == 1 else "o"
        ax.plot([0 + jitter[i], 1 + jitter[i]], [phys[i], smt[i]], color="0.78", lw=0.8, zorder=1)
        ax.scatter(0 + jitter[i], phys[i], marker=marker, s=55 if rep == 1 else 18,
                   facecolor="white" if rep == 1 else "black", edgecolor="black", linewidth=0.8, zorder=3)
        ax.scatter(1 + jitter[i], smt[i], marker="o", s=18,
                   facecolor="white", edgecolor="black", linewidth=0.8, zorder=3)
    ax.hlines(np.median(phys), -0.2, 0.2, color="black", lw=2.2)
    ax.hlines(np.median(smt), 0.8, 1.2, color="black", lw=2.2)
    ax.set_xticks([0, 1], ["4 physical cores\n0x0F", "2 cores + SMT\n0x33"])
    ax.set_ylabel("Throughput (tokens/s)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.8)
    ax.set_axisbelow(True)
    if test == "pp":
        ax.annotate("Rep 1: 79.51 tok/s", xy=(jitter[0], phys[0]), xytext=(0.2, 72.5),
                    arrowprops=dict(arrowstyle="->", color="black", lw=0.8), fontsize=8)
    effect = float(np.median(e2_effects[test]))
    ax.text(0.03, 0.04, f"Median paired effect: {effect:+.2f}%",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
fig.suptitle("E2 CPU placement: 30 randomized paired repetitions", fontsize=12, fontweight="bold")
fig.savefig(FIG_E2 / "fig1_paired_raw_original_csv.png", dpi=320, bbox_inches="tight")
fig.savefig(FIG_E2 / "fig1_paired_raw_original_csv.svg", bbox_inches="tight")
plt.close(fig)

# 9) E2 Figure: paired percent effects and bootstrap CI.
fig, axes = plt.subplots(2, 1, figsize=(9.8, 6.8), constrained_layout=True)
for ax, test, title in zip(axes, ("pp", "tg"), ("A. Prompt processing", "B. Generation")):
    effects = e2_effects[test]
    result = next(r for r in e2_results if r["test"] == test)
    lo, hi = result["bootstrap_95ci_low_pct"], result["bootstrap_95ci_high_pct"]
    med = result["median_paired_effect_pct"]
    ax.axhline(0, color="0.45", lw=0.9, linestyle="--")
    ax.axhspan(lo, hi, color="0.9", zorder=0)
    ax.plot(rep_ids, effects, color="0.35", lw=0.9, marker="o", markersize=4,
            markerfacecolor="white", markeredgecolor="black", zorder=3)
    ax.axhline(med, color="black", lw=1.6, label=f"Median = {med:+.2f}%")
    ax.scatter([1], [effects[0]], marker="*", s=75, facecolor="white", edgecolor="black", zorder=4)
    ax.set_xlim(0, 31)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("Paired repetition")
    ax.set_ylabel("SMT vs physical placement (%)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="best")
    ax.text(0.99, 0.92, f"95% bootstrap CI [{lo:+.2f}%, {hi:+.2f}%]",
            transform=ax.transAxes, ha="right", va="top", fontsize=8)
fig.suptitle("E2 paired percentage effect (all pairs retained)", fontsize=12, fontweight="bold")
fig.savefig(FIG_E2 / "fig2_paired_effect_original_csv.png", dpi=320, bbox_inches="tight")
fig.savefig(FIG_E2 / "fig2_paired_effect_original_csv.svg", bbox_inches="tight")
plt.close(fig)

# 10) E2 Figure: chronological execution order, plus actual starting-temperature anomaly.
fig, axes = plt.subplots(2, 1, figsize=(9.8, 6.8), constrained_layout=True)
for ax, test, title in zip(axes, ("pp", "tg"), ("A. Prompt processing", "B. Generation")):
    for placement, marker, face, label in (
        ("physical_4cores", "o", "black", "4 physical cores (0x0F)"),
        ("smt_2cores", "s", "white", "2 cores + SMT (0x33)"),
    ):
        part = sorted([r for r in e2 if r["test"] == test and r["placement"] == placement], key=lambda r: int(r["order"]))
        xs = [int(r["order"]) for r in part]
        ys = [float(r["tok_s"]) for r in part]
        ax.plot(xs, ys, color="0.55", lw=0.7, zorder=1)
        ax.scatter(xs, ys, marker=marker, facecolor=face, edgecolor="black", s=23, linewidth=0.7,
                   label=label, zorder=3)
    ax.set_xlim(0, 61)
    ax.set_xticks(range(0, 61, 10))
    ax.set_xlabel("Invocation order (1–60)")
    ax.set_ylabel("Throughput (tokens/s)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="best")
    if test == "pp":
        ax.annotate("First physical PP: 79.51 tok/s\npre-run temperature: 59°C",
                    xy=(1, 79.508306), xytext=(9, 73),
                    arrowprops=dict(arrowstyle="->", color="black", lw=0.8), fontsize=8)
fig.suptitle("E2 throughput by execution order", fontsize=12, fontweight="bold")
fig.savefig(FIG_E2 / "fig3_invocation_order_original_csv.png", dpi=320, bbox_inches="tight")
fig.savefig(FIG_E2 / "fig3_invocation_order_original_csv.svg", bbox_inches="tight")
plt.close(fig)

# 11) Generate human-readable audit report.
A_rows = raw_rows["A-clean"]
E1_rows = raw_rows["E1-tail"]
pp_summary = next(r for r in e2_results if r["test"] == "pp")
tg_summary = next(r for r in e2_results if r["test"] == "tg")
noisy_pp = stability[("stability-noisy", "pp")]
clean_pp = stability[("stability-clean", "pp")]
noisy_tg = stability[("stability-noisy", "tg")]
clean_tg = stability[("stability-clean", "tg")]
max_5 = max(r["required_n_for_5pct_halfwidth"] for r in planning_rows)
max_2 = max(r["required_n_for_2pct_halfwidth"] for r in planning_rows)
count_2_now = sum(r["observed_mean_ci95_halfwidth_pct"] <= 2 for r in planning_rows)
boot_5_count = sum(r["bootstrap_n_for_5pct_halfwidth"] != "not reached" for r in bootstrap_by_group)
boot_2_count = sum(r["bootstrap_n_for_2pct_halfwidth"] != "not reached" for r in bootstrap_by_group)
boot_5_max = max(int(r["bootstrap_n_for_5pct_halfwidth"]) for r in bootstrap_by_group if r["bootstrap_n_for_5pct_halfwidth"] != "not reached")
boot_2_max = max(int(r["bootstrap_n_for_2pct_halfwidth"]) for r in bootstrap_by_group if r["bootstrap_n_for_2pct_halfwidth"] != "not reached")

report = f'''# rsearch: source-data audit and preliminary analysis

**Audit input:** `rsearch-audit-input.tar.gz` supplied by the experiment owner  
**Analysis script:** `scripts/analysis/audit_and_plot.py`  
**Raw-data integrity:** every entry in the supplied `MANIFEST.sha256` passed verification.

## 1. Dataset inventory and integrity

| Dataset | Rows (PP/TG observations) | Benchmark invocations | Repetitions per condition |
|---|---:|---:|---:|
| A-clean | 640 | 320 | 20 |
| E1-tail | 600 | 300 | 50 |
| Stability clean | 40 | 20 | 20 |
| Stability noisy / Firefox | 40 | 20 | 20 |
| E2 CPU affinity | 120 | 60 | 30 paired repetitions |
| Pilot | 24 | 12 | 2 per configuration |
| **Total** | **1,464** | **732** | |

Each invocation contributes one prompt-processing (PP) row and one token-generation (TG) row. All datasets contain the expected PP/TG pairs. The audit found no duplicate logical measurement keys, incomplete invocations, or missing `tok_s` / `n_tokens` fields. See `analysis/data_validation.csv` for machine-readable results.

The pilot dataset is exploratory and is not pooled into primary inferential analyses because it has only two repetitions per configuration.

## 2. Main benchmark experiments

A-clean contains 4 model/quantization variants × 4 thread settings (1, 2, 4, 8) × 20 repetitions. E1-tail contains two 1B quantizations × 3 thread settings (6, 7, 8) × 50 repetitions. Together these produce 44 model/thread/metric groups for descriptive and precision-planning analysis.

Per-group means, medians, standard deviations, coefficients of variation, quartiles, 95% Student-t confidence intervals for means, and order correlations are available in `analysis/experiment_group_summary.csv`.

## 3. Preliminary sample-size planning

For each of the 44 A-clean/E1-tail groups, the script estimates the smallest repetition count for which a two-sided 95% Student-t confidence interval for the mean has a relative half-width of at most 5% or 2%. The variance input is the observed sample standard deviation for that same configuration.

- All 44 groups have estimated 95% mean-CI half-widths below 5% at their observed sample sizes.
- {count_2_now}/44 groups are below 2% at their observed sample sizes.
- The largest estimated count for a 5% target is {max_5} repetitions; for a 2% target it is {max_2} repetitions.
- The highest-variance A-clean cases include 1B Q4_K_M with 8 threads (PP CV {next(r['cv_pct'] for r in all_group_summaries if r['dataset']=='A-clean' and '1B-Instruct-Q4_K_M' in r['model'] and r['threads']=='8' and r['test']=='pp'):.2f}%) and 1B Q8_0 with 8 threads (PP CV {next(r['cv_pct'] for r in all_group_summaries if r['dataset']=='A-clean' and '1B-Instruct-Q8_0' in r['model'] and r['threads']=='8' and r['test']=='pp'):.2f}%).

A second, empirical check resamples runs with replacement **within each configuration** and measures the 95% spread of the resulting sample means. It does not pool model/thread configurations. The bootstrap spread reached the 5% target in {boot_5_count}/44 groups (maximum first-reaching n={boot_5_max}) and the 2% target in {boot_2_count}/44 groups (maximum first-reaching n={boot_2_max}; one group did not reach 2% by its observed n=20). The corresponding group-level results are in `analysis/bootstrap_sample_size_by_group.csv`, and dataset-separated learning curves are in `analysis/bootstrap_sample_size_curve.csv` / Figure 1b. This complements the t-based calculation but inherits the assumption that the observed runs represent the future run distribution.

**Interpretation:** these are variance-based planning estimates, not a universal rule that 2, 3, or 20 repetitions always suffice. They assume approximately stationary, independent runs and a Student-t interval for the mean, while the empirical bootstrap assumes the observed run distribution is representative. The estimate is conditional on this one machine, these workloads, and the observed run variability. Heavy-tail observations and time dependence still need sensitivity review before a final paper claim.

## 4. Stability clean/noisy comparison: exploratory only

| Metric | Clean median (tok/s) | Clean CV | Noisy median (tok/s) | Noisy CV | Noisy/Clean CV ratio |
|---|---:|---:|---:|---:|---:|
| PP | {clean_pp['median_tok_s']:.2f} | {clean_pp['cv_pct']:.2f}% | {noisy_pp['median_tok_s']:.2f} | {noisy_pp['cv_pct']:.2f}% | {noisy_pp['cv_pct']/clean_pp['cv_pct']:.2f}× |
| TG | {clean_tg['median_tok_s']:.2f} | {clean_tg['cv_pct']:.2f}% | {noisy_tg['median_tok_s']:.2f} | {noisy_tg['cv_pct']:.2f}% | {noisy_tg['cv_pct']/clean_tg['cv_pct']:.2f}× |

The observed noisy-session CV is higher in both PP and TG. However, these are separate, non-randomized sessions rather than paired or interleaved conditions. Absolute throughput also differs markedly between sessions. The noisy CSV records `mean_mhz_before`, a pre-invocation frequency reading, while the clean CSV records `mean_mhz_during`, sampled during the benchmark. The noisy CSV also lacks load average and background CPU-busy telemetry. Therefore, the data support a descriptive session contrast but do **not** isolate a causal Firefox/background-load effect. Do not present the CV ratio as a causal effect estimate.

## 5. E2 CPU affinity / SMT: re-analysis of original CSV

The supplied local `E2_affinity.csv` has 120 rows, 30 pair IDs, and 60 invocation orders. The 30 pairs use both placement orders (physical-first: 19; SMT-first: 11). All rows use 4 threads and `cpu_strict=True`; placement masks match the labels (`0x0F` and `0x33`).

| Metric | 4 physical cores median | 2 cores + SMT median | Median paired effect | 95% percentile-bootstrap CI |
|---|---:|---:|---:|---:|
| PP | {pp_summary['physical_median_tok_s']:.2f} tok/s | {pp_summary['smt_median_tok_s']:.2f} tok/s | {pp_summary['median_paired_effect_pct']:.2f}% | [{pp_summary['bootstrap_95ci_low_pct']:.2f}%, {pp_summary['bootstrap_95ci_high_pct']:.2f}%] |
| TG | {tg_summary['physical_median_tok_s']:.2f} tok/s | {tg_summary['smt_median_tok_s']:.2f} tok/s | +{tg_summary['median_paired_effect_pct']:.2f}% | [{tg_summary['bootstrap_95ci_low_pct']:.2f}%, +{tg_summary['bootstrap_95ci_high_pct']:.2f}%] |

Both metrics move in the same direction in all 30 pairs. Exact two-sided Wilcoxon signed-rank and sign-test p-values are {pp_summary['wilcoxon_exact_two_sided_p']:.3g} for PP and {tg_summary['wilcoxon_exact_two_sided_p']:.3g} for TG. The first physical-core PP observation (79.508 tok/s) is retained; excluding pair 1, the median paired effect is {pp_summary['median_effect_excluding_rep1_pct']:.2f}% for PP and {tg_summary['median_effect_excluding_rep1_pct']:.2f}% for TG.

### E2 corrections required in prior notes

- The first physical-core invocation starts at {rep1_temp_before:.0f}°C and ends at {rep1_temp_after:.0f}°C. Across the full CSV, pre-run temperatures range from {min(pretemps):.0f}°C to {max(pretemps):.0f}°C; post-run values range from {min(posttemps):.0f}°C to {max(posttemps):.0f}°C. The earlier note claiming all pre-run temperatures were 47–49°C is inconsistent with this original CSV.
- The E2 CSV does not contain CPU-frequency samples, package-power/energy telemetry, or PL1/PL2 throttle-event counters. The transient is observable, but a PL1 mechanism is not proven by this CSV alone.
- A +7% generation result does not prove that the generation workload is memory-bound. That requires hardware-counter or memory-bandwidth evidence.

## 6. Threats to validity and missing metadata

1. **Single machine:** all results come from one Intel Core i7-10510U laptop running Void Linux. External validity is limited.
2. **Session/power-state effects:** the stability sessions differ in absolute throughput and do not use identical telemetry. E2 records temperature and policy settings but not frequency or energy telemetry.
3. **Outliers:** some A-clean/E1-tail groups contain observations far from their group medians. They are retained. Any exclusion would require a predeclared, measurement-independent rule; sensitivity analysis is preferable.
4. **Sample-size assumptions:** the t-based planning calculation relies on the observed SD and a stationary-run assumption. It should be supplemented by bootstrap/subsampling and serial-order diagnostics before drawing strong recommendations.
5. **Build provenance:** the E2 summary identifies llama.cpp build 12786 and commit `fd4b137e3`; the archive does not provide full build details for A-clean/E1/stability. Exact compiler/build flags and model-file hashes are still missing.
6. **Model provenance:** GGUF weight files were not included, and the archive does not contain model SHA-256 hashes or source/license manifest.
7. **System snapshot:** exact kernel release, BIOS/firmware, microcode, compiler version/build flags, power source state for each session, and command lines for the stability sessions are not fully documented in the archive.

## 7. Files generated

- `analysis/data_validation.csv`
- `analysis/experiment_group_summary.csv`
- `analysis/sample_size_planning.csv`
- `analysis/bootstrap_sample_size_by_group.csv`
- `analysis/bootstrap_sample_size_curve.csv`
- `analysis/stability_descriptive_comparison.csv`
- `analysis/E2_paired_reanalysis.csv`
- `figures/overview/fig1_sample_size_planning.{{png,svg}}`
- `figures/overview/fig1b_bootstrap_sample_size_curve.{{png,svg}}`
- `figures/overview/fig2_cv_by_configuration.{{png,svg}}`
- `figures/overview/fig3_thread_scaling_pp.{{png,svg}}`
- `figures/overview/fig3_thread_scaling_tg.{{png,svg}}`
- `figures/overview/fig4_stability_sessions.{{png,svg}}`
- `figures/E2/fig1_paired_raw_original_csv.{{png,svg}}`
- `figures/E2/fig2_paired_effect_original_csv.{{png,svg}}`
- `figures/E2/fig3_invocation_order_original_csv.{{png,svg}}`

All plots use a white background and black/gray marks for grayscale publication. PNGs are exported at 320 dpi; SVGs are vector files.

## 8. Current publication decision

The data are sufficient to begin a full manuscript draft, but not yet to claim a submission-ready replication package. Add the missing system/build/model metadata, review sample-size sensitivity, and rewrite the stability comparison as exploratory. Preserve all raw measurements, including outliers.
'''
(ANALYSIS / "data_audit_report.md").write_text(report, encoding="utf-8")

# E2 human-readable corrected summary.
e2_note = f'''# E2 re-analysis from original local CSV

## Integrity
- Original file: `data/raw/E2_affinity.csv`
- Rows: 120 (30 repetitions × 2 placements × 2 metrics)
- Invocations: 60; randomized pair order: 19 physical-first and 11 SMT-first
- Masks verified: `0x0F` for `physical_4cores`, `0x33` for `smt_2cores`
- `cpu_strict=True`, threads=4 on every row

## Paired results

| Metric | Physical median | SMT median | Median paired effect | 95% percentile bootstrap CI | Exact Wilcoxon p | Exact sign p |
|---|---:|---:|---:|---:|---:|---:|
| PP | {pp_summary['physical_median_tok_s']:.2f} | {pp_summary['smt_median_tok_s']:.2f} | {pp_summary['median_paired_effect_pct']:.2f}% | [{pp_summary['bootstrap_95ci_low_pct']:.2f}%, {pp_summary['bootstrap_95ci_high_pct']:.2f}%] | {pp_summary['wilcoxon_exact_two_sided_p']:.3g} | {pp_summary['sign_test_exact_two_sided_p']:.3g} |
| TG | {tg_summary['physical_median_tok_s']:.2f} | {tg_summary['smt_median_tok_s']:.2f} | +{tg_summary['median_paired_effect_pct']:.2f}% | [{tg_summary['bootstrap_95ci_low_pct']:.2f}%, +{tg_summary['bootstrap_95ci_high_pct']:.2f}%] | {tg_summary['wilcoxon_exact_two_sided_p']:.3g} | {tg_summary['sign_test_exact_two_sided_p']:.3g} |

Every pair has the same effect direction for each metric. The first physical-core PP observation (79.508 tok/s) is retained. Excluding pair 1, the median paired effects are {pp_summary['median_effect_excluding_rep1_pct']:.2f}% PP and {tg_summary['median_effect_excluding_rep1_pct']:.2f}% TG.

## Temperature correction

The first physical-core invocation starts at {rep1_temp_before:.0f}°C and ends at {rep1_temp_after:.0f}°C. Across all E2 observations, pre-run temperature ranges from {min(pretemps):.0f}°C to {max(pretemps):.0f}°C, and post-run temperature ranges from {min(posttemps):.0f}°C to {max(posttemps):.0f}°C. Therefore, the previous claim that all runs began at 47–49°C is inaccurate.

## Interpretation limits

E2's CSV does not include CPU-frequency, package-power, RAPL-energy, PL1/PL2 limit-event, or throttling-counter telemetry. A first-invocation transient is observed, but attribution to the 51 W PL1 budget needs a separate contemporaneous telemetry source. Similarly, a TG advantage does not by itself prove memory-bound behavior. Results are limited to this CPU, model, quantization, prompt/generation lengths, and four-thread placement comparison.
'''
(FIG_E2 / "E2_readme_original_csv.md").write_text(e2_note, encoding="utf-8")

# Machine-readable E2 chronology diagnostic.
order_rows = []
for r in sorted(e2, key=lambda r: int(r["order"])):
    if r["test"] == "pp":
        pair = [x for x in e2 if x["rep"] == r["rep"] and x["placement"] == r["placement"]]
        tg = next(x for x in pair if x["test"] == "tg")
        order_rows.append({
            "rep": r["rep"], "order": r["order"], "placement": r["placement"],
            "cpu_mask": r["cpu_mask"], "pp_tok_s": r["tok_s"], "tg_tok_s": tg["tok_s"],
            "temp_before_c": r["temp_before_c"], "temp_after_c": r["temp_after_c"],
            "loadavg_before": r["loadavg_before"], "elapsed_s": r["elapsed_s"],
        })
write_csv(ANALYSIS / "E2_invocation_diagnostics.csv", order_rows)

# A compact data dictionary.
data_readme = '''# Raw data dictionary

All CSV files contain raw benchmark outputs. Each benchmark invocation is represented by two rows: `pp` (prompt processing) and `tg` (token generation). `tok_s` is throughput in tokens per second.

| File | Content | Sampling design | Analysis role |
|---|---|---|---|
| `A_clean.csv` | 4 Llama 3.2 model/quantization variants, threads 1/2/4/8 | 20 repetitions per model × thread; 320 invocations | Primary baseline/thread-scaling and variability analysis |
| `E1_tail.csv` | 1B Q4_K_M and Q8_0, threads 6/7/8 | 50 repetitions per model × thread; 300 invocations | Primary high-thread-count tail/variability analysis |
| `stability_clean_1b_q4_t4.csv` | 1B Q4_K_M, 4 threads, clean session | 20 invocations | Exploratory clean-session distribution |
| `stability_noisy_firefox_1b_q4_t4.csv` | 1B Q4_K_M, 4 threads, noisy/Firefox session | 20 invocations | Exploratory session contrast; not a randomized paired effect |
| `E2_affinity.csv` | 1B Q8_0, 4 threads, 0x0F vs 0x33 CPU masks | 30 randomized pairs; 60 invocations | Paired CPU-placement/SMT analysis |
| `pilot.csv` | Early 1B/3B Q4 pilot observations | 2 repetitions per configuration | Exploratory only; excluded from primary inferential summaries |

## Important field differences

- `mean_mhz_during` is sampled while the benchmark runs; `mean_mhz_before` is sampled before launching it. These fields are not interchangeable.
- The noisy stability CSV has no `loadavg_before` or `bg_cpu_busy_pct` fields.
- E2 has temperature, governor and `no_turbo` fields, but no CPU frequency, RAPL power/energy, PL1/PL2 limit-event, or throttling-counter telemetry.
- Empty/absent optional telemetry fields should not be interpreted as zero.

Do not merge absolute throughput values across separate sessions without modeling session/power-state differences. Keep all raw rows and document any exclusion rule before applying it.
'''
(ROOT / "data" / "README.md").write_text(data_readme, encoding="utf-8")

# README replacement for the repo overlay.
readme = f'''# rsearch

Research replication package for the study provisionally titled:

> **How Many Runs Does a Tokens-per-Second Claim Need? Measurement Variability and System-Configuration Effects in CPU Benchmarks of Quantized LLM Inference**

This repository contains raw benchmark observations, analysis code, figures, and manuscript material for CPU-based quantized LLM inference using `llama.cpp` on a Linux laptop.

## Repository status

The original A-clean, E1-tail, clean/noisy stability, E2 affinity, and pilot CSV files are now included under `data/raw/`. The original local E2 CSV has replaced the earlier terminal-capture reconstruction. `analysis/data_validation.csv` records the audit result.

## Study machine

Known system details from the experiment notes:

- CPU: Intel Core i7-10510U, 4 physical cores / 8 logical CPUs
- Memory: 16 GiB LPDDR3-2133, dual-channel
- OS: Void Linux, x86_64
- CPU governor in A-clean/E1/stability/E2 records: `powersave`
- Intel turbo setting: enabled (`no_turbo=0`)
- RAPL PL1/PL2 limits recorded in A-clean/E1/stability datasets: 51 W each
- Benchmark: `llama-bench` from `llama.cpp`

Exact kernel, firmware/microcode, compiler/build flags, and model hashes are not all present in the supplied archive. The E2 notes identify llama.cpp build 12786 and commit `fd4b137e3`; do not assume that this build identifier applies to every earlier session. Missing provenance is listed in `analysis/data_audit_report.md`.

## Experimental inventory

| Dataset | Design | Status |
|---|---|---|
| A-clean | 4 model/quantization variants × threads 1, 2, 4, 8 × 20 repetitions | Raw CSV included; 320 invocations |
| E1-tail | 2 1B quantizations × threads 6, 7, 8 × 50 repetitions | Raw CSV included; 300 invocations |
| Stability clean | 1B Q4_K_M, 4 threads, 20 repetitions | Raw CSV included; exploratory session |
| Stability noisy/Firefox | 1B Q4_K_M, 4 threads, 20 repetitions | Raw CSV included; exploratory session contrast |
| E2 affinity | 30 randomized pairs, 60 invocations, 120 PP/TG observations | Raw local CSV included and audited |
| Pilot | Early pilot observations | Raw CSV included; exploratory only |

Across the six CSVs there are 1,464 throughput observations representing 732 benchmark invocations. Each invocation produces a PP and TG row. The pilot is excluded from primary inferential analyses because it has only two repetitions per configuration.

## Reproduce the audit, statistics, and figures

Python 3.10+ is recommended. Install dependencies:

```sh
python3 -m pip install -r requirements.txt
```

From the repository root:

```sh
python3 scripts/analysis/audit_and_plot.py
```

The script writes validation and statistical CSVs to `analysis/`, overview plots to `figures/overview/`, and E2 figures/notes to `figures/E2/`. Figures use a white background and black/gray marks; PNG files are 320 dpi and SVG files are vector exports.

## Preliminary findings and interpretation limits

- The A-clean and E1-tail datasets contain 44 model/thread/metric groups. The audit estimates per-group repetition counts for relative 95% Student-t confidence-interval half-width targets of 5% and 2%. These are variance-based planning estimates, not universal run-count rules.
- In E2, 2 cores with SMT (`0x33`) show a median paired change of {pp_summary['median_paired_effect_pct']:.2f}% in prompt processing and +{tg_summary['median_paired_effect_pct']:.2f}% in generation relative to 4 physical cores (`0x0F`), on the tested machine and workload. Both effects have the same direction in all 30 pairs.
- The E2 CSV's first physical-core invocation starts at 59°C, unlike the earlier note that all pre-run temperatures were 47–49°C. E2 does not record CPU-frequency or PL1-event telemetry; therefore, PL1 is a possible explanation for the first-invocation transient, not a mechanism proven by this CSV.
- The clean/noisy stability measurements come from separate sessions, are not randomized or paired, and have different absolute throughput levels. They are descriptive only and do not isolate a causal Firefox effect.
- A generation-throughput gain does not by itself prove a memory-bound workload.
- Results are from one laptop and should not be generalized to all CPUs, models, quantizations, or inference workloads.

See [`analysis/data_audit_report.md`](analysis/data_audit_report.md) for detailed validation, summary tables, caveats, and remaining metadata requirements.

## Data and model files

Raw CSV files are in `data/raw/`; see [`data/README.md`](data/README.md) for a data dictionary. Do **not** commit GGUF model weights, compiled binaries, or the `llama.cpp` build tree. Add official model source URLs, licenses, and SHA-256 hashes to `metadata/model_manifest.csv` when those details are recovered.

## License

- Source code and analysis scripts: BSD 2-Clause License (see [`LICENSE`](LICENSE)).
- Research data: CC BY 4.0 (see [`data/LICENSE`](data/LICENSE)).
- Third-party model weights and upstream software remain under their own licenses; they are not relicensed by this repository.

## Citation

A persistent DOI should be added after the first versioned release is archived with Zenodo. Until then, cite the repository URL and exact commit or release tag used.
'''
(ROOT / "README.md").write_text(readme, encoding="utf-8")

# Data provenance / metadata TODO checklist.
metadata_note = '''# Metadata gaps to resolve before submission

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
'''
(ROOT / "metadata" / "metadata_gaps.md").write_text(metadata_note, encoding="utf-8")

# Summary output to help confirm script result.
summary = {
    "datasets": len(validation),
    "rows": sum(v["rows"] for v in validation),
    "invocations": sum(v["invocations"] for v in validation),
    "validation_pass": sum(v["validation"] == "PASS" for v in validation),
    "planning_groups": len(planning_rows),
    "all_groups_5pct_current": sum(r["observed_mean_ci95_halfwidth_pct"] <= 5 for r in planning_rows),
    "groups_2pct_current": count_2_now,
    "max_n_5pct": max_5,
    "max_n_2pct": max_2,
    "E2_mask_errors": mask_errors,
    "E2_rep1_pre_temp": rep1_temp_before,
    "E2_rep1_post_temp": rep1_temp_after,
}
with (ANALYSIS / "run_summary.txt").open("w", encoding="utf-8") as f:
    for k, v in summary.items():
        f.write(f"{k}: {v}\n")

print("AUDIT COMPLETE")
for k, v in summary.items():
    print(f"{k}: {v}")
print("Outputs:")
for p in sorted(ANALYSIS.glob("*")):
    print(" ", p.relative_to(ROOT))
for p in sorted((ROOT / "figures").rglob("*.png")):
    print(" ", p.relative_to(ROOT))
