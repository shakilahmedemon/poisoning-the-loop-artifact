# Poisoning the Loop — version 1.1.0 revision data

Version 1.1.0, 17 December 2026. Xiaobing Sun, MD Shakil Ahmed, Sipeng Zhang and Min Wang, Yangzhou University.

These files accompany the revision of *Poisoning the Loop: Family-Specific Recall Loss in an Early-Deployment Windows Malware Detector*. The historical aggregate tables remain in [`../v1.0.0/`](../v1.0.0/). Original BODMAS and EMBER2024 records are not redistributed.

## T07 clean-stream reliability

`clean_metrics.csv` reports the 11 monthly T07 metrics on the unused 64,000-record EMBER2024 Win64 sample (4,000 records per month, positions 4,001--8,000 in SHA-256 order). `clean_family_metrics.csv` reports family-level support and recall; `clean_metric_summary.csv` gives monthly means and ranges. `clean_cohort_manifest.csv` identifies the selected records by month and SHA-256 without including feature vectors. `t07_runtime.json`, `t07_validation.json`, `t07_protocol_execution_log.md` and `t07_runtime_report.md` document the run. The model was a 100-tree LightGBM refitted on earlier months only, threshold 0.5, with 2,000 record-bootstrap draws per month (seed 20261217).

The 11 evaluation months were February--December 2024. All months contained both classes and 4,000 records; no month was inconclusive. Unknown-family malware support was reported separately and excluded from family recall. The clean sample is one deterministic subset; it does not validate poisoning persistence or transfer from BODMAS.

## T08 monitoring audit

`clean_alarm_summary.csv` is the 144-cell synthetic monitoring summary (Shewhart/EWMA/CUSUM; shifts 0, 0.02, 0.05 and 0.10; label coverage 0.5, 0.75, 0.9 and 1.0; label delay 0, 1 and 2 months; 2,000 evaluation runs per cell). `t08_calibration.json` records the calibration and thresholds; `cost_table.csv` records T07 fit/score costs; `t08_runtime.json` records the T08 run. `old_clean_stream_audit.json` recomputes the prior clean-stream claims C036--C038 from raw evaluation outputs. `t08_monitoring_audit.md` records the audit, negative findings and governance limits.

The trajectories are abstract and non-operational. The results do not establish prevention, recovery, advance warning or poisoning protection. Human review time was not measured.

## T05 verification

`natural_f1_verification.csv` and `verified_summary_tables.csv` record the T05 natural-input and numerical verification. The metric unit tests and the complete release package are included in the Zenodo version 1.1.0 archive (DOI: [10.5281/zenodo.25316735](https://doi.org/10.5281/zenodo.25316735)).

## Checksums

`SHA256SUMS` covers the files in this directory except itself. The full 45-file release candidate, including code, protocol, supplement and all revision outputs, is attached to the [GitHub v1.1.0 release](../../releases/tag/v1.1.0) and archived at the Zenodo DOI above.
