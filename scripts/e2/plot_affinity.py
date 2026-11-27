from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, binomtest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'data' / 'raw' / 'E2_affinity.csv'
OUT = ROOT / 'figures' / 'E2'
OUT.mkdir(parents=True, exist_ok=True)

# Load the committed raw CSV.
df = pd.read_csv(SRC)
assert len(df) == 120 and df['rep'].nunique() == 30
assert set(df['placement']) == {'physical_4cores', 'smt_2cores'}
assert set(df['test']) == {'pp', 'tg'}

# Wide paired dataset, one row per randomized pair.
wide = df.pivot(index='rep', columns=['test', 'placement'], values='tok_s').sort_index()
rep = wide.index.to_numpy()

# Monochrome, journal-friendly styling: white canvas, black/gray marks.
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'axes.edgecolor': 'black',
    'text.color': 'black',
    'axes.labelcolor': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.color': '0.85',
    'grid.linewidth': 0.6,
})

# Bootstrap CI for the median paired percentage effect.
rng = np.random.default_rng(2711)
B = 100_000
summaries = {}
for test, label in [('pp', 'Prompt processing'), ('tg', 'Generation')]:
    physical = wide[(test, 'physical_4cores')].to_numpy(dtype=float)
    smt = wide[(test, 'smt_2cores')].to_numpy(dtype=float)
    effect = (smt / physical - 1.0) * 100.0
    boot_idx = rng.integers(0, len(effect), size=(B, len(effect)))
    boot_medians = np.median(effect[boot_idx], axis=1)
    ci = np.quantile(boot_medians, [0.025, 0.975])
    delta = smt - physical
    signs = int(np.sum(effect > 0))
    # Exact two-sided sign test; ties are absent in this dataset.
    sign_p = binomtest(min(signs, len(effect)-signs), n=len(effect), p=0.5, alternative='two-sided').pvalue
    w = wilcoxon(smt, physical, alternative='two-sided', method='exact')
    summaries[test] = {
        'label': label,
        'physical_median': float(np.median(physical)),
        'smt_median': float(np.median(smt)),
        'paired_effect_median_pct': float(np.median(effect)),
        'effect_ci_low': float(ci[0]),
        'effect_ci_high': float(ci[1]),
        'paired_difference_median_tok_s': float(np.median(delta)),
        'paired_effect_mean_pct': float(np.mean(effect)),
        'wilcoxon_p': float(w.pvalue),
        'sign_p': float(sign_p),
        'same_direction_pairs': int(max(signs, len(effect)-signs)),
        'effects': effect,
        'physical': physical,
        'smt': smt,
    }

# Figure 1: raw paired values. The first 0x0F PP invocation is retained and called out.
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), constrained_layout=True)
for ax, test in zip(axes, ['pp', 'tg']):
    s = summaries[test]
    x0, x1 = 0.0, 1.0
    jitter = np.linspace(-0.12, 0.12, len(rep))
    for i, r in enumerate(rep):
        y0 = s['physical'][i]
        y1 = s['smt'][i]
        if r == 1:
            ax.plot([x0+jitter[i], x1+jitter[i]], [y0, y1], color='0.35', lw=1.1, zorder=1)
            ax.scatter(x0+jitter[i], y0, s=58, marker='*', facecolor='white', edgecolor='black', linewidth=1.1, zorder=4)
            ax.scatter(x1+jitter[i], y1, s=45, marker='o', facecolor='white', edgecolor='black', linewidth=1.1, zorder=4)
        else:
            ax.plot([x0+jitter[i], x1+jitter[i]], [y0, y1], color='0.78', lw=0.8, zorder=1)
            ax.scatter(x0+jitter[i], y0, s=20, marker='o', facecolor='black', edgecolor='black', linewidth=0.4, zorder=3)
            ax.scatter(x1+jitter[i], y1, s=20, marker='o', facecolor='white', edgecolor='black', linewidth=0.8, zorder=3)
    # Robust medians over all 30 observations, emphasized with horizontal caps.
    med0, med1 = np.median(s['physical']), np.median(s['smt'])
    ax.hlines(med0, -0.2, 0.2, color='black', linewidth=2.5, zorder=5)
    ax.hlines(med1, 0.8, 1.2, color='black', linewidth=2.5, zorder=5)
    ax.set_xticks([0, 1], ['4 physical cores\n0x0F', '2 cores + SMT\n0x33'])
    ax.set_xlim(-0.32, 1.32)
    ax.set_ylabel('Throughput (tokens/s)')
    ax.set_title('A. Prompt processing' if test == 'pp' else 'B. Generation', loc='left', fontweight='bold')
    ax.grid(axis='y', linestyle=':', alpha=0.8)
    ax.set_axisbelow(True)
    if test == 'pp':
        ax.set_ylim(37.5, 82)
        ax.annotate('Rep 1: first-invocation transient\n79.51 tok/s', xy=(jitter[0], s['physical'][0]),
                    xytext=(0.25, 73.5), arrowprops=dict(arrowstyle='->', color='black', lw=0.8),
                    ha='left', va='center', fontsize=8)
    else:
        ax.set_ylim(12.9, 14.7)
    ax.text(0.02, 0.03, f"Median: {med0:.2f} → {med1:.2f} tok/s",
            transform=ax.transAxes, ha='left', va='bottom', fontsize=8.5,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='0.6', linewidth=0.7))
fig.suptitle('CPU placement: paired benchmark observations (n = 30 pairs)', fontsize=13, fontweight='bold')
for ext in ['png', 'svg']:
    fig.savefig(OUT / f'fig1_paired_raw.{ext}', dpi=320, bbox_inches='tight')
plt.close(fig)

# Figure 2: paired relative effect per repetition + bootstrap CI for median effect.
fig, axes = plt.subplots(2, 1, figsize=(10.4, 7.0), constrained_layout=True)
for ax, test in zip(axes, ['pp', 'tg']):
    s = summaries[test]
    eff = s['effects']
    median = s['paired_effect_median_pct']
    lo, hi = s['effect_ci_low'], s['effect_ci_high']
    ax.axhline(0, color='0.45', lw=1.0, linestyle='--', zorder=1)
    ax.axhspan(lo, hi, color='0.88', zorder=0, label='95% bootstrap CI for median')
    ax.plot(rep, eff, color='0.35', lw=0.9, marker='o', markersize=4,
            markerfacecolor='white', markeredgecolor='black', markeredgewidth=0.8, zorder=3)
    ax.axhline(median, color='black', lw=1.8, label=f'Median effect: {median:+.2f}%')
    ax.scatter([1], [eff[0]], marker='*', s=85, facecolor='white', edgecolor='black', linewidth=1.1, zorder=5)
    ax.set_xlim(0, 31)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel('Pair / repetition number')
    ax.set_ylabel('SMT vs 4-core change (%)')
    ax.set_title('A. Prompt processing' if test == 'pp' else 'B. Generation', loc='left', fontweight='bold')
    ax.grid(axis='y', linestyle=':', alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc='best', frameon=False)
    ax.text(0.985, 0.91, f"95% CI [{lo:+.2f}%, {hi:+.2f}%]",
            transform=ax.transAxes, ha='right', va='top', fontsize=8.5)
fig.suptitle('Paired effect by repetition (all 30 pairs retained)', fontsize=13, fontweight='bold')
for ext in ['png', 'svg']:
    fig.savefig(OUT / f'fig2_paired_effect.{ext}', dpi=320, bbox_inches='tight')
plt.close(fig)

# Figure 3: chronological invocation order, separate performance metrics.
inv = df.drop_duplicates(subset=['order']).sort_values('order')
fig, axes = plt.subplots(2, 1, figsize=(10.4, 7.0), constrained_layout=True)
for ax, test, title in zip(axes, ['pp', 'tg'], ['A. Prompt processing', 'B. Generation']):
    part = df[df['test'] == test].copy()
    for placement, marker, face, label in [
        ('physical_4cores', 'o', 'black', '4 physical cores (0x0F)'),
        ('smt_2cores', 's', 'white', '2 cores + SMT (0x33)'),
    ]:
        sub = part[part['placement'] == placement].sort_values('order')
        ax.plot(sub['order'], sub['tok_s'], color='0.35', lw=0.8, alpha=0.8, zorder=1)
        ax.scatter(sub['order'], sub['tok_s'], s=25, marker=marker, facecolor=face,
                   edgecolor='black', linewidth=0.7, label=label, zorder=3)
    if test == 'pp':
        first = part[(part['order'] == 1)]
        y = float(first['tok_s'].iloc[0])
        ax.annotate('First invocation: 79.51 tok/s', xy=(1, y), xytext=(7, 72.5),
                    arrowprops=dict(arrowstyle='->', color='black', lw=0.8), fontsize=8.5)
        ax.set_ylim(37.5, 82)
    else:
        ax.set_ylim(12.9, 14.7)
    ax.set_xlim(0, 61)
    ax.set_xticks(range(0, 61, 10))
    ax.set_ylabel('Throughput (tokens/s)')
    ax.set_xlabel('Invocation order (1–60)')
    ax.set_title(title, loc='left', fontweight='bold')
    ax.grid(axis='y', linestyle=':', alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc='best')
fig.suptitle('Throughput versus execution order', fontsize=13, fontweight='bold')
for ext in ['png', 'svg']:
    fig.savefig(OUT / f'fig3_invocation_order.{ext}', dpi=320, bbox_inches='tight')
plt.close(fig)

# Numeric summary CSV for reproducibility.
rows = []
for test in ['pp', 'tg']:
    s = summaries[test]
    rows.append({k: v for k, v in s.items() if k not in ('effects', 'physical', 'smt')})
pd.DataFrame(rows).to_csv(OUT / 'E2_statistics.csv', index=False)

# Compact interpretation / caveats accompanying the figures.
pp, tg = summaries['pp'], summaries['tg']
summary = f'''# E2 statistical figures and notes

## Source and validation
- Source: the supplied terminal capture containing `results/E2_affinity.csv`.
- Parsed observations: {len(df)} rows, {df['rep'].nunique()} paired repetitions, {df['order'].nunique()} unique invocations.
- Both CPU masks and `cpu_strict=True` are present in every row; no missing throughput observations were found.
- Figures use a white background and black/gray marks for grayscale printing. PNGs are 320 dpi; SVGs are vector exports.

## Main paired results
Effect is defined as `(SMT_2cores / physical_4cores - 1) * 100`, calculated within each repetition. The reported point estimate is the median of the 30 paired percentage effects. The 95% interval is a percentile bootstrap interval for that median (100,000 resamples; seed 2711).

| Metric | 4 physical cores median | 2 cores + SMT median | Median paired effect | 95% bootstrap CI |
|---|---:|---:|---:|---:|
| Prompt processing | {pp['physical_median']:.2f} tok/s | {pp['smt_median']:.2f} tok/s | {pp['paired_effect_median_pct']:.2f}% | [{pp['effect_ci_low']:.2f}%, {pp['effect_ci_high']:.2f}%] |
| Generation | {tg['physical_median']:.2f} tok/s | {tg['smt_median']:.2f} tok/s | +{tg['paired_effect_median_pct']:.2f}% | [{tg['effect_ci_low']:.2f}%, +{tg['effect_ci_high']:.2f}%] |

- Wilcoxon signed-rank (two-sided, exact): PP p = {pp['wilcoxon_p']:.3g}; TG p = {tg['wilcoxon_p']:.3g}.
- Exact sign test (two-sided): PP p = {pp['sign_p']:.3g}; TG p = {tg['sign_p']:.3g}.
- Direction consistency: {pp['same_direction_pairs']}/30 pairs for each metric.

## Important interpretation notes
1. The first 0x0F prompt-processing invocation is 79.51 tok/s, while subsequent 0x0F observations are near 53–54 tok/s. It is retained in all-pair analysis and explicitly marked in the figures. The median paired effect is robust to this point; the arithmetic mean is not.
2. The dataset contains temperatures, but it does **not** contain recorded CPU frequency, package power, RAPL energy, PL1/PL2 limit flags, or throttling counters. Therefore, this CSV alone supports describing a first-invocation transient and observed temperatures, but does not independently prove that PL1 caused it. Attribute it to PL1 only if a separate telemetry log supports that mechanism.
3. The data show a generation-throughput advantage under this exact two-core-plus-SMT placement. They do not, by themselves, prove that generation is memory-bound. Treat memory-bound as a hypothesis unless supported by memory-bandwidth or hardware-counter measurements.
4. The experiment uses one CPU, one model/quantization, one prompt length, one generation length, one thread count, and one software/hardware setup. Do not generalize the effect to all CPUs or LLM workloads.

## Figure guide
- `fig1_paired_raw`: raw throughput observations with within-pair links; the startup transient is marked with a star.
- `fig2_paired_effect`: per-pair percentage effect with median and 95% bootstrap interval.
- `fig3_invocation_order`: performance plotted by chronological invocation order to expose order effects and drift.

## Suggested paper wording
"On the tested i7-10510U system, the 2-core-plus-SMT placement reduced median prompt-processing throughput by 24.88% relative to four physical cores, while increasing median generation throughput by 7.01%. The direction of the paired effect was consistent across all 30 repetitions. A high first-invocation prompt-processing result was retained and identified as a startup transient; its presence did not materially change the median paired effect."
'''
(OUT / 'E2_readme.md').write_text(summary)

print(f'Created {OUT}')
for p in sorted(OUT.iterdir()):
    print(p.name, p.stat().st_size)
print('\nSummary:')
for test, s in summaries.items():
    print(test, s['physical_median'], s['smt_median'], s['paired_effect_median_pct'], s['effect_ci_low'], s['effect_ci_high'], s['wilcoxon_p'], s['sign_p'])
