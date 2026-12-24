# Family-level malware recall monitoring

**Xiaobing Sun, MD Shakil Ahmed, Sipeng Zhang and Min Wang**  
Yangzhou University, China

## Version 2.0.0

Version 2.0.0 adds a synthetic study of family-level recall monitoring under sparse and delayed labels. The assessment covers 54 scenarios, two monitors and 42 matched comparisons of support, label coverage and reporting delay. The archive includes the calibration and assessment outputs, simulation code, pointwise intervals, the figure script and an offline verifier.

The BODMAS and EMBER2024 aggregates are separate historical evidence. The simulated alarm rates describe the specified scenarios. The release contains aggregate data and the supplementary analyses, with no raw records or binaries. Earlier versions remain available under their original identifiers.

- [Download the data and verifier](https://github.com/shakilahmedemon/poisoning-the-loop-artifact/releases/download/v2.0.0/Family_Recall_Monitoring_v2.0.0.zip)
- [Supplementary analyses](supplement/v2.0.0/Supplement_v2.0.0.pdf)
- [Run instructions](data/v2.0.0/README.md) and [matched comparisons](data/v2.0.0/option_c/one_factor_contrasts.csv)
- [Zenodo v2.0.0](https://doi.org/10.5281/zenodo.25594661) · [Zenodo version history](https://doi.org/10.5281/zenodo.25125967)

From the repository root, use Python 3.10 or later to run the offline checks.

```sh
python -I -B data/v2.0.0/verify.py
```

The verifier checks the saved results and the 42 contrasts. For the simulation replay, follow the pinned environment instructions in the data guide. The earlier release remains citable by its own DOI.

## Historical study and earlier releases

### Poisoning the Loop: Family-Specific Recall Loss in an Early-Deployment Windows Malware Detector

**Xiaobing Sun, MD Shakil Ahmed, Sipeng Zhang and Min Wang**
Yangzhou University, China

[Archived dataset v1.1.0 · Zenodo](https://doi.org/10.5281/zenodo.25316735) · [Earlier v1.0.0 archive](https://doi.org/10.5281/zenodo.25125968) · [v1.0.0 data dictionary](data/v1.0.0/README.md) · [v1.1.0 revision data](data/v1.1.0/README.md) · [v1.1.0 supplement](supplement/supplement.pdf) · [Verification script](verify_release.py)

The earlier study used the following evidence. The BODMAS analysis measures how long a family-specific recall gap persists on a shared nine-month calendar. The EMBER2024 analysis measures clean-stream trade-offs and adds the T07/T08 clean-stream reliability and monitoring audit. Neither establishes protection under exposure.

## Which files should I use?

The [v1.1.0 supplement](supplement/supplement.pdf) corrects a table reference and removes an obsolete upload notice. The [archived supplement](supplement/revised_supplement.pdf) is retained for reproducibility. The upload mentioned there was completed on 17 December 2026. The measurements and dataset DOI are unchanged.

For the **64,000-record EMBER2024 sample**, see [monthly clean-stream metrics](data/v1.1.0/clean_metrics.csv) and [synthetic monitoring results](data/v1.1.0/clean_alarm_summary.csv). Mean recall was 0.963 across 11 months. These two evaluations address clean performance and alarm behavior separately from the historical BODMAS study.

To check the revision files with GNU coreutils, run the following from the repository root.

```sh
(cd data/v1.1.0 && sha256sum -c SHA256SUMS)
```

## Verify the original eight aggregate tables

Download and extract the repository ZIP from GitHub or use a local checkout. From the repository root, run the following with Python 3.10 or later.

```sh
python verify_release.py
```

The check uses only the Python standard library. It reads the bundled data offline, makes no changes and exits with a nonzero status on failure. No model files, original corpora or training dependencies are needed.

To check an independent download, extract the [Zenodo archive](https://zenodo.org/records/25125968) and pass the directory containing `SHA256SUMS` as the argument. Keep the script in the repository because it also reads the supplementary figure files.

```sh
python verify_release.py "/path/to/extracted/dataset"
```

The script verifies the pinned manifest and all eight v1.0.0 CSV checksums. The v1.1.0 revision files carry their own data/v1.1.0/SHA256SUMS alongside the new T05/T07/T08 outputs. It checks the expected data grids, reconstructs the duration and recurrence measures from monthly gaps, and prints selected comparisons. It checks interval coverage by group and ordering of endpoints.

## Regenerate all eight archived tables

Use a fresh Python 3.13 environment in the repository root. The statistical replay was tested with Python 3.13.17 and NumPy 2.5.3. The [replay script](reproduce_intervals.py) and [summary calculations](review_stats.py) use the saved measurements below. The eight archived CSVs serve as comparison targets and supply the output column names.

```sh
python -m pip install numpy==2.5.3
python reproduce_intervals.py regenerated
```

Expect eight PASS lines covering 1,894 data rows. The script checks each field in row order, using absolute tolerance 1e-12 for floating-point values. The output directory must be new. Omit its name for a read-only check. Equivalent decimal representations can differ at the byte level.

| Saved input | Unit | Regenerated results |
|---|---|---|
| [Paired differences](review/paired_differences.csv) | 19,284 record rows with 20 aligned policy and seed columns | 1,080 monthly gaps and intervals, 600 endpoint rows, 36 shared-calendar intervals |
| [Monthly trajectory rates](review/trajectory_rates.csv) and the regenerated gaps | 120 trajectories over 13 months | 120 seed summaries including depth, duration, recurrence and performance shifts |
| [Deployment counts](review/clean_cost.csv) | 450 clean monthly observations across five seeds, two policies and three arms | 30 paired effects and eight observed follow-ups, including two development outcomes |
| [Filter counts](review/clean_filter.csv) | 165 clean monthly observations across five seeds and three arms | Ten overall and ten family-specific paired comparisons |

### Statistical protocol

Each paired entry is the clean binary decision minus the exposed binary decision for the same record. The 385,680 differences preserve the joint outcomes needed for resampling without publishing original identifiers, scores or feature vectors. Columns end in the seed number. Keep the supplied row order for exact pseudorandom replay.

Within each variant, family and month, the script draws records with replacement, applying identical weights to all 20 columns. It uses NumPy's default generator seeded with 2027, 10,000 monthly draws followed by 2,000 shared-calendar draws per block, and the 2.5th and 97.5th percentiles. Monthly draws are independent across months. A shared-calendar replicate combines the corresponding draw from each of the nine months. Recurrence requires an initial episode, a break and a later qualifying month.

The seed analysis uses normalized trapezoidal areas over September 2019 through September 2020. Inertness is the nine-month mean difference between natural and evaluated clean-model family recall. The clean EMBER2024 comparisons average monthly rate differences equally over February through December 2024. Follow-ups use the month after each hold, excluding decisions beyond the observation window.

These inputs are supplementary GitHub files. The immutable Zenodo v1.0.0 archive contains the eight output tables. The replay tests the statistical analysis from saved measurements. It does not recreate model fitting, recover omitted raw predictions or certify unrelated historical runs.

## Reading the results

| Manuscript comparison | Expected result | Evidence |
|---|---|---|
| BODMAS, six-field comparison (V6/6), `wacatac` | Mean initial duration of 5.80 months under random selection and 0.50 under uncertainty selection | [Seed summaries](data/v1.0.0/seed_metrics.csv) · [Shared-calendar intervals](data/v1.0.0/shared_calendar.csv) |
| Recurrence under random selection, V6/6, `wacatac` | 9 of 10 under D0, 1 under D1 and 9 under D2. Pooling adjacent sparse months is a separate analysis with 8 recurrences in 9 eligible runs | [Endpoint definitions and results](data/v1.0.0/definitions.csv) |
| EMBER2024, hold versus ordinary promotion | Mean recall loss of 0.072 percentage points under random selection and 0.170 under uncertainty selection | [Paired seed differences](data/v1.0.0/clean_cost_paired_seed_effects.csv) |
| EMBER2024, filter minus size-matched random removal | Overall recall +0.415, benign false-positive rate +1.406 and `wacatac` recall +0.645 percentage points | [Overall](data/v1.0.0/clean_filter_paired_seed_effects.csv) · [Family](data/v1.0.0/clean_filter_wacatac_paired_recall.csv) |

A positive BODMAS gap means clean recall exceeds exposed recall. The initial duration counts consecutive qualifying months from the start. At the principal threshold, D0 requires a gap strictly greater than 0.15. D1 skips months with fewer than 100 family records. D2 applies D0 and requires a positive lower interval bound, without the D1 size restriction. Seed variation is conditional on the same calendar.

## Selected source files

| Analysis | File | How to read it |
|---|---|---|
| Monthly BODMAS gaps | [Monthly estimates](data/v1.0.0/monthly.csv) | V8/8, January–September 2020. Each family and policy has ten seeds per month. |
| Paired sensitivity | [Five-seed comparison](results/results_ablation_malware_trigger.csv) | Use the `wacatac` rows for seeds 0–4. Only the evaluation changes. The five-seed random-selection mean of 6.00 months and the ten-seed V8/8 mean of 6.60 use different seed sets. |
| Reference comparisons | [Reference audit](results/bodmas_mechanism_reference_audit.csv) | Seven arms with ten seeds each. The common reference is clean random selection. The script checks coverage and finite values. |
| Monthly clean-stream differences | [Paired confusion counts](review/figure_4.csv) | Uncertainty sampling, seed 0, February–December 2024. Subtract matched promotion from hold for recall and false-positive rate. |
| Next-month outcomes | [Follow-up counts](data/v1.0.0/clean_hold_next_month.csv) | Select the six evaluation rows. The script verifies all three rate differences per row against equal denominators. |

The monthly clean-stream comparison uses an additional aggregate extract from the clean seed-0 evaluation export, outside the Zenodo archive. Recall is TP / (TP + FN) and the false-positive rate is FP / (FP + TN). Multiply rate differences by 100 to obtain percentage points.

## Historical versions and citation

Cite **Sun, X., Ahmed, M. S., Zhang, S. and Wang, M. (2026). *Poisoning the Loop: Aggregate evaluation data* (v1.1.0). Zenodo. [10.5281/zenodo.25316735](https://doi.org/10.5281/zenodo.25316735)**. The earlier version is at [10.5281/zenodo.25125968](https://doi.org/10.5281/zenodo.25125968).

The [frozen v1.0.0 dataset](data/v1.0.0/) contains 1,894 rows across eight CSV files. The [v1.1.0 revision data](data/v1.1.0/) add the T05/T07/T08 outputs and audit records. The [v1.1.0 release](https://github.com/shakilahmedemon/poisoning-the-loop-artifact/releases/tag/v1.1.0) preserves the original files at commit `197806f9f78dbf27d6ce04feb6949a2098f385c8`.

The [earlier results](results/), [research code](code/) and [environment lockfile](requirements.lock.txt) cover multiple stages of the study. Older outputs include exploratory runs and different seed sets. Use the links above for the corresponding manuscript comparisons. The aggregate checks do not retrain models or independently validate every historical result.
