# Figure catalog

All figures are monochrome (white background, black/gray marks). PNG figures are exported at 320 dpi; SVG figures are vector versions.

| Figure | Path | Content | Main caveat |
|---|---|---|---|
| Fig. 1 | `figures/overview/fig1_sample_size_planning.png` | Plug-in t-interval repetition estimates by model/thread/phase | Conditional on observed CV and stationary independent runs |
| Fig. 1b | `figures/overview/fig1b_bootstrap_sample_size_curve.png` | Within-configuration bootstrap mean-spread curves | Resampling limited to each group's observed sample size |
| Fig. 2 | `figures/overview/fig2_cv_by_configuration.png` | CV distribution across A-clean/E1-tail groups | Descriptive, includes all observations |
| Fig. 3a | `figures/overview/fig3_thread_scaling_pp.png` | PP median throughput normalized to one-thread median | A-clean configurations only |
| Fig. 3b | `figures/overview/fig3_thread_scaling_tg.png` | TG median throughput normalized to one-thread median | A-clean configurations only |
| Fig. 4 | `figures/overview/fig4_stability_sessions.png` | Clean and noisy-labelled session distributions | Separate sessions; not causal |
| E2 Fig. 1 | `figures/E2/fig1_paired_raw_original_csv.png` | PP/TG observations by placement | Original E2 CSV; pair information in separate figure |
| E2 Fig. 2 | `figures/E2/fig2_paired_effect_original_csv.png` | Paired percentage effects and bootstrap interval | All 30 pairs retained |
| E2 Fig. 3 | `figures/E2/fig3_invocation_order_original_csv.png` | Throughput by invocation order | First physical PP invocation begins at 59°C |

Use the SVG for camera-ready editing and the PNG for quick previews. Captions in a manuscript must preserve the caveats listed above.
