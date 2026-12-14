# Poisoning the Loop: Family-Specific Recall Loss in an Early-Deployment Windows Malware Detector

**Xiaobing Sun, MD Shakil Ahmed, Sipeng Zhang and Min Wang**
Yangzhou University, China

[Archived dataset · Zenodo](https://doi.org/10.5281/zenodo.25125968) · [Data dictionary](data/v1.0.0/README.md) · [Verification script](verify_release.py)

This repository accompanies the manuscript. The BODMAS analysis measures how long a family-specific recall gap persists on a shared nine-month calendar. The EMBER2024 analysis measures clean-stream trade-offs. It does not establish protection under exposure.

## Verify the aggregate results

Download and extract the repository ZIP from GitHub or use a local checkout. From the repository root, run the following with Python 3.10 or later.

```sh
python verify_release.py
```

The check uses only the Python standard library. It reads the bundled data offline, makes no changes and exits with a nonzero status on failure. No model files, original corpora or training dependencies are needed.

To check an independent download, extract the [Zenodo archive](https://zenodo.org/records/25125968) and pass the directory containing `SHA256SUMS` as the argument. Keep the script in the repository because it also reads the supplementary figure files.

```sh
python verify_release.py "/path/to/extracted/dataset"
```

The script verifies the pinned manifest and all eight CSV checksums. It checks the expected data grids, reconstructs the duration and recurrence measures from monthly gaps, and prints selected comparisons. It checks interval coverage by group and ordering of endpoints. Regenerating the bootstrap intervals would require record-level predictions.

## Reading the results

| Manuscript comparison | Expected result | Evidence |
|---|---|---|
| BODMAS, six-field comparison (V6/6), `wacatac` | Mean initial duration of 5.80 months under random selection and 0.50 under uncertainty selection | [Seed summaries](data/v1.0.0/seed_metrics.csv) · [Shared-calendar intervals](data/v1.0.0/shared_calendar.csv) |
| Recurrence under random selection, V6/6, `wacatac` | 9 of 10 seeds under D0, 1 under D1 and 9 under D2 | [Endpoint definitions and results](data/v1.0.0/definitions.csv) |
| EMBER2024, hold versus ordinary promotion | Mean recall loss of 0.072 percentage points under random selection and 0.170 under uncertainty selection | [Paired seed differences](data/v1.0.0/clean_cost_paired_seed_effects.csv) |
| EMBER2024, filter minus size-matched random removal | Overall recall +0.415, benign false-positive rate +1.406 and `wacatac` recall +0.645 percentage points | [Overall](data/v1.0.0/clean_filter_paired_seed_effects.csv) · [Family](data/v1.0.0/clean_filter_wacatac_paired_recall.csv) |

A positive BODMAS gap means clean recall exceeds exposed recall. The initial duration counts consecutive qualifying months from the start. At the principal threshold, D0 requires a gap strictly greater than 0.15. D1 skips months with fewer than 100 family records. D2 applies D0 and requires a positive lower interval bound, without the D1 size restriction. Seed variation is conditional on the same calendar.

## Figure sources

| Figure | File | How to read it |
|---|---|---|
| 1 · Monthly BODMAS gaps | [Monthly estimates](data/v1.0.0/monthly.csv) | V8/8, January–September 2020. Each family and policy has ten seeds per month. |
| 2 · Paired sensitivity | [Five-seed comparison](results/results_ablation_malware_trigger.csv) | Use the `wacatac` rows for seeds 0–4. Only the evaluation changes. The five-seed random-selection mean of 6.00 months and the ten-seed V8/8 mean of 6.60 use different seed sets. |
| 3 · Reference comparisons | [Reference audit](results/bodmas_mechanism_reference_audit.csv) | Seven arms with ten seeds each. The common reference is clean random selection. The script checks coverage and finite values. |
| 4 · Monthly clean-stream differences | [Paired confusion counts](review/figure_4.csv) | Uncertainty sampling, seed 0, February–December 2024. Subtract matched promotion from hold for recall and false-positive rate. |
| 5 · Next-month outcomes | [Follow-up counts](data/v1.0.0/clean_hold_next_month.csv) | Select the six evaluation rows. The script verifies all three rate differences per row against equal denominators. |

Figure 4 uses an additional aggregate extract from the clean seed-0 evaluation export, outside the Zenodo archive. Recall is TP / (TP + FN) and the false-positive rate is FP / (FP + TN). Multiply rate differences by 100 to obtain percentage points.

## Versions and citation

Cite **Sun, X., Ahmed, M. S., Zhang, S. and Wang, M. (2026). *Poisoning the Loop: Aggregate evaluation data* (v1.0.0). Zenodo. [10.5281/zenodo.25125968](https://doi.org/10.5281/zenodo.25125968)**.

The [frozen dataset](data/v1.0.0/) contains 1,894 rows across eight CSV files. Its original README mentions a full Git commit in the paper. The current manuscript identifies the data by DOI and links to this repository. For an exact copy of the GitHub supplement, record the commit you used separately.

The [earlier results](results/), [research code](code/) and [environment lockfile](requirements.lock.txt) cover multiple stages of the study. Older outputs include exploratory runs and different seed sets. Use the links above for the corresponding manuscript comparisons. The aggregate checks do not retrain models or independently validate every historical result.
