# Research package release checklist

## Data and code
- [ ] All six source CSVs are present under `data/raw/`.
- [ ] `sha256sum -c MANIFEST.sha256` succeeds for the original acquisition archive; retain the acquisition manifest.
- [ ] `python3 scripts/analysis/audit_and_plot.py` runs from the repository root.
- [ ] `analysis/data_validation.csv` reports PASS for all datasets.
- [ ] A second person reviews the statistical code and independently checks the main numerical claims.
- [ ] Outliers remain in the raw data; any sensitivity exclusion is explicitly documented.

## Provenance
- [ ] Complete `metadata/model_manifest_template.csv` with exact model URLs, licenses, and GGUF SHA-256 hashes.
- [ ] Complete one `metadata/environment_manifest_template.md` per session where records exist.
- [ ] Record llama.cpp commits/build IDs and compiler/build flags for A-clean, E1-tail, stability, and E2 separately.
- [ ] Recover exact historical commands, random seeds, cooldowns, and AC/battery state where possible.
- [ ] Never infer missing telemetry. Mark values `not recorded`.

## Manuscript
- [ ] Replace all `[MISSING]` and `[TO CONFIRM]` markers.
- [ ] Verify every numeric statement against the raw CSVs and analysis outputs.
- [ ] Keep the clean/noisy comparison explicitly non-causal.
- [ ] Do not attribute the E2 first-run transient to PL1 without contemporaneous power/frequency telemetry.
- [ ] Do not describe TG as memory-bound without counter/bandwidth evidence.
- [ ] Recheck current EMSE author instructions and scope before submission.

## Archival release
- [ ] Freeze a specific Git commit and create a tagged GitHub release (e.g. `v0.1.0`).
- [ ] Connect the repository to Zenodo and archive that exact release.
- [ ] Add the generated DOI to `CITATION.cff`, README, and the manuscript Data Availability statement.
- [ ] Cite both the DOI and the exact Git commit in the manuscript.
