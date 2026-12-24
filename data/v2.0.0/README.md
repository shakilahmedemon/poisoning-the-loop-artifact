# Aggregate replication package

Extract the entire ZIP. From its root, run `python -I -B verify.py` with Python 3.10 or later. On systems using python3, substitute that command for python. The check uses the standard library, runs offline, reads files relative to the script and writes no results to disk. No installation, account, accelerator or private input is required. A failure returns a nonzero exit status.

## Expected results

For wacatac, mean initial duration is 5.80 months under random selection and 0.50 under uncertainty selection in V6/6. Nine random trajectories show recurrence. V8/8 under random selection gives 6.60 months. The separate clean-stream evaluation yields mean monthly recall 0.9627003162. The verifier reports PASS for all 42 matched contrasts after checking the historical summaries and simulation grid.

## Guide to the evidence

All CSV files have headers. Fractions use the unit interval for probabilities. Fields ending in _pp report percentage points. Empty monitoring detection fields indicate an inapplicable or unavailable estimate.

- Table 6 and the threshold analysis. monthly.csv contains 1,080 paired recall gaps over January through September 2020. Keys are variant, family, policy, seed and month. The gap is clean minus exposed recall. Variant labels distinguish the study configurations. seed_metrics.csv contains 120 trajectory summaries. definitions.csv contains 600 sensitivity rows. D0 uses a strict threshold, D1 skips support below 100 and D2 additionally requires a positive lower bound on the full calendar. Recurrence requires two separate above-threshold episodes. Skipping sparse months differs from pooling them. shared_calendar.csv contains reported interval endpoints. natural_f1_verification.csv records the comparison of unmodified-input summaries against the reported rounded values.
- Table 12 and the supplementary monthly results. clean_metrics.csv records counts and rates for 11 evaluation months (44,000 records) after five initial months (20,000 records). clean_family_metrics.csv gives monthly support and true positives. Family eligibility requires at least 20 records. clean_metric_summary.csv summarizes the monthly estimates. cost_table.csv gives observed computation times.
- Table 13 and the supplementary monitoring results. t08_calibration.json gives the simulation settings and baseline. clean_alarm_summary.csv contains 144 combinations of monitor, shift, coverage and label delay. Zero-shift rows assess false alarms.
- Earlier deployment-cost comparisons. clean_cost_paired_seed_effects.csv records differences across five seeds. clean_hold_next_month.csv distinguishes six evaluation outcomes from two development outcomes. clean_filter_paired_seed_effects.csv and clean_filter_wacatac_paired_recall.csv report overall and family differences.

## Scope

SHA256SUMS covers every other file. The script checks the saved aggregates, including all historical endpoint rows, monthly confusion-count metrics, weighted family recall, hold comparisons and monitoring grid consistency. It checks interval ordering and reported rounding. It does not refit models, regenerate confidence intervals or simulated trajectories, or reconstruct individual predictions, pooled sparse months or all secondary experiments. The archived input data remain subject to their providers' terms. No raw samples, individual file hashes, trained models or account credentials are included. The manuscript and Additional file 1 supply the study design, figures and interpretation.


## Additional summaries

primary_contrast.csv gives the ten paired restricted durations and leave-one-out means. The verifier uses the 0.975 quantile for nine degrees of freedom. tiles.csv counts strictly affected seeds. family_coverage.csv separates malware record coverage from eligible family counts. monitor_endpoints.csv distinguishes months from run maxima. inference_comparison.csv compares 40-row and ten-block summaries (benefit is ungated minus gated, the reverse of Table 9). scenarios.csv adds binomial standard errors to the 144 cells. These derived summaries do not include raw gate decisions or individual monitoring paths.

Optional simulation check: python monitoring.py uses NumPy to replay all 144 simulated monitoring cells. Run without optimization so assertions remain enabled.

Optional plots: run python figures.py in a writable directory to recreate Figures 1, 9 and 10 from aggregate data. The plots directory receives three PDFs. The figure script uses NumPy and Matplotlib. Tested versions: Python 3.13.17, NumPy 2.5.4, Matplotlib 3.11.2. The core checks use only the standard library.

Post hoc gate sensitivity

Each row in data/influence.csv reports an ungated-minus-gated reduction and paired p-value for ten seed blocks (omit None) or nine (omit one seed). Each block averages four policy-family cells equally. The verification script checks full-sample agreement, omission coverage, the Holm adjustment in each family and reported ranges. It does not reconstruct the fits or re-estimate the raw p-values.

Option C primary synthetic monitoring assessment

The option_c folder provides the frozen design, simulation code, calibration, final scenario outputs and Wilson intervals. The earlier monitoring script covers a distinct historical simulation, not the primary Option C analysis. To replay Option C in a private CPU Kaggle environment with NumPy 2.1.3, run python option_c/option_c_monitoring.py --mode final --output /kaggle/working/option_c_final. The folder must not exist when the script starts. Compare the two CSV outputs. Runtime metadata can differ. The offline verifier checks the result grid and published selected values without a rerun.

The reviewer plan omits a local filesystem path. Its scientific configuration is unchanged.

The post hoc one-factor analysis pairs scenario summaries that differ only in support, coverage or delay. The 42 contrasts include changes under a five-point decline and under no decline. Run the offline verifier to confirm every contrast against the frozen assessment. To regenerate the main factor plot with Matplotlib, run python option_c/plot_one_factor.py option_c/one_factor_contrasts.csv option_c_detection.pdf.
