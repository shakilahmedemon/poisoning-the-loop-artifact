# Poisoning the Loop — aggregate evaluation data

Version 1.0.0, 12 December 2026. Xiaobing Sun, MD Shakil Ahmed, Sipeng Zhang and Min Wang, Yangzhou University.

These data accompany *Poisoning the Loop: Family-Specific Recall Loss in an Early-Deployment Windows Malware Detector*. The CSV files contain measurements and summary statistics. Obtain the original BODMAS and EMBER2024 datasets from their providers.

## BODMAS

The unit of comparison is a paired trajectory for one family, selection policy, training seed and variant. The same evaluation calendar is shared across seeds. V6/6 and V8/8 use six and eight fields respectively. V8/6 changes only the evaluation fields. The separate historical five-seed sensitivity analysis in the paper uses a subset of seeds.

- seed_metrics.csv contains the 120 trajectories. Horizon is initial episode duration in months. Depth and mean gap are recall differences on the unit scale. Affected counts all qualifying months. Recurrent indicates a later episode. AUT denotes area under the time curve.
- monthly.csv reports January to September 2020 support n, clean minus exposed recall gap and its paired 95% interval (lo, hi) for each of 1,080 trajectory-months.
- definitions.csv records the endpoints under each rule. D0 uses the point gap, D1 skips months with fewer than 100 family records and D2 also requires a positive lower confidence bound. Delta is the strict recall-gap threshold. The principal comparison uses 0.15.
- shared_calendar.csv reports 95% limits for the mean horizon, number of recurrent seeds and mean affected months under shared within-month resampling.

## EMBER2024

The clean-stream comparisons use seeds 0–4. Columns ending in pp use percentage points.

- clean_cost_paired_seed_effects.csv reports recall loss and false-positive rate reduction by policy and comparison.
- clean_filter_paired_seed_effects.csv and clean_filter_wacatac_paired_recall.csv report filter minus comparator differences for overall performance and family recall respectively.
- clean_hold_next_month.csv reports paired confusion counts and hold minus promotion differences. Restrict phase to evaluation for the six eligible decisions. TP, FN, TN and FP are true positives, false negatives, true negatives and false positives.

SHA256SUMS covers the CSV files in this directory. The repository version is identified by the full Git commit in the paper.
