# T08 monitoring audit and governance assessment

**Status:** T07 and T08 are complete. T07 ran on Kaggle under the approved T04 protocol; T08 used the T07 monthly metrics for a non-operational synthetic monitoring evaluation. This file records the historical/prior monitoring audit and the new T07/T08 evidence.

## 1. Scope and evidence boundary

T08 audits the monitoring evidence in the historical BODMAS study and the prior clean-stream cost analysis, evaluates generic regression monitoring on clean-stream reliability metrics with abstract non-operational synthetic trajectories, and assesses operational controls. It does not execute malware, attack a production system, or claim that an alarm prevents loss. All simulation outputs are non-operational; no real deployment data are used for the synthetic trajectories.

## 2. Audit of saved monitoring summaries

### 2.1 Historical defender-side probe

Sources: `figs/review_probe_seed_bootstrap.csv`, `results/step6/statistical_summary.json`, `paper/cose_revision/step10/localization.csv`, T05 verified tables, T06 inference review.

- **Unit and flags:** a monthly family--policy--seed score is the maximum probe gap across families; a month is flagged if the maximum strict gap exceeds theta; a run is flagged if any month crosses. The 180 exposed and 180 clean policy--seed--months come from 20 trajectories per arm across nine months (T05).
- **Exact-trigger discrimination:** maximum-gap AUROC 0.940; at theta = 0.3, 125/180 exposed and 0/180 clean policy--seed--months flagged.
- **Localization:** 40 family-labeled pairs (two nominated targets per trajectory); target shared the largest gap in 13--16 of 222--256 flagged exposed family--months across theta 0.2--0.5, i.e. 5.46--6.25% versus the 1/15 uniform benchmark 6.67%; seed-bootstrap intervals include the benchmark. The probe detects exposure but does not reliably localize the target.
- **Held-out calibration:** the k12 alarm threshold was the maximum of the other seeds' clean scores. On this calendar, 20/20 exposed runs were detected with 1/20 clean false alarms; the seed-cluster 95% interval for FPR is 0--15%. This is a retrospective calibration, not a prospective operational guarantee.
- **Alarm timing:** the half-pool probe was calibrated on clean development months; over nine later months, seed 6 crossed in February and never signaled; two sfone seeds signaled without a loss crossing. Pooled probe scores are target-agnostic. No advance warning, localization guarantee, or benefit of holding an update is established.
- **Calibration provenance:** Table 8 intervals resample ten seeds 20,000 times preserving policies, arms and trajectories; counts use leave-one-seed-out clean calibration. The probe's threshold choices and the held-out timing procedure are retrospective and differ across analyses; this is disclosed in the candidate.

### 2.2 Prior clean-stream monitoring/cost summaries (C036–C038)

Sources: raw evaluation outputs for seeds 0--4 in the preserved `clean_cost_*` and `clean_filter_*` archives; recomputed by `audit_old_clean_stream.py`; results in `old_clean_stream_audit.json`.

- **Cohort:** 64,000 manifest records; 16 months of 4,000 records; five seeds; 11 evaluation months (2024-02 through 2024-12).
- **Audit-and-hold vs ordinary promotion (five-seed mean of 11 monthly rates):**
  - random: recall change **-0.0724 pp**, FPR change **+0.1712 pp**;
  - uncertainty: recall change **-0.1699 pp**, FPR change **-0.0020 pp**.
- **Filtering (sev_fixed_discard):**
  - vs unfiltered: recall **+0.5620 pp**, FPR **+1.6575 pp**;
  - vs random removal: recall **+0.4152 pp**, FPR **+1.4056 pp**.
- These match the supplement's reported values and validate C036–C038. The analysis is retrospective on one shared calendar; it measures deployment cost, not protection under poisoning exposure.

## 3. Operational controls and governance

| Control | Current evidence | Status / recommendation |
|---|---|---|
| Data provenance | T02 manifest; T03 BODMAS/EMBER2024 audits; pinned archive hashes and prior/new sample digests; scripts in revision workspace | Implemented for the audit; production systems need an equivalent immutable lineage record |
| Label verification | Provider labels/family metadata; T07 uses full labels; no human verification timing measured; T08 simulates unavailable/delayed labels | Proposed: separate malware-status labels and confirmed family labels; record label source, version and arrival date |
| Model versioning | T07 refits monthly on cumulative past labels; fixed model configuration and seed; no production registry | Implemented in analysis; production needs model artifact IDs, training-period manifests and approval states |
| Approval gates | T04 protocol approved and frozen; T13 release approval recorded; no production gate tested | Proposed: approval before promotion and before label-policy changes; record approver and date |
| Rollback / hold | Prior clean audit-and-hold measured a small deployment cost, not protection under exposure; T07/T08 do not test intervention benefit | Untested recommendation only; do not claim hold, rollback or intervention improves security |
| Audit logging | Sample manifests, runtime, monthly metrics, alarm summary and test outputs retained; no human review-time measurement | Proposed: retain model version, label delay, alarm/decision and review outcome per month |

## 4. Negative and inconclusive findings retained

- The historical probe did not localize the affected family reliably; intervals include the uniform benchmark.
- The probe missed some episodes; one seed crossed late and never signaled; some signals occurred without target-family loss crossing.
- The adaptive attacker evaded the fixed-pattern screen; insertion-time gates showed limited selectivity (T05/T06).
- The prior clean audit-and-hold/filter summaries are deployment-cost observations, not poisoning protection evidence.
- T07/T08 monitor signals are not prevention, recovery or advance-warning evidence.

## 5. T07 clean-stream reliability (completed)

**Run:** Kaggle kernel `profshakil/poisoning-the-loop-t07-clean-stream-reliability`, approved T04 protocol, 2026-12-17. **Cohort:** unused EMBER2024 Win64 sample of 64,000 records (4,000 per month, positions 4,001--8,000 in SHA order; prior-sample overlap 0; new-sample digest `1f18aab7857134627bb95740f78fcf1354aefc1bba096d1db9e766f1fcb46192`); 2,568 features. **Chronology:** initial training 2023-09--2024-01 (20,000 labels); evaluation 2024-02--2024-12 (4,000 per month); past-only fitting, 100-tree LightGBM, threshold 0.5, bootstrap 2,000 draws (seed 20261217).

- **Overall monthly means [min, max]:** precision **0.9658** [0.9525, 0.9729]; recall **0.9627** [0.9485, 0.9756]; F1 **0.9642** [0.9553, 0.9701]; FPR **0.0203** [0.0159, 0.0289]; PR-AUC **0.9942** [0.9909, 0.9962]; support-weighted family recall **0.9886** [0.9755, 0.9958].
- **Support:** every month had 4,000 records and both classes; **no month was inconclusive or label-unavailable**. Eligible families (at least 20 positive records in the month) numbered 6--10; 83 family-month rows were eligible out of 2,021 family-month rows. Unknown/family-missing malware support was 243--429 records per month and was excluded from family recall, not counted as detection failure.
- **Runtime:** 1,965.7 s wall; 791.1 s feature extraction; monthly fit 18.7--38.0 s; peak RSS 1,894 MB on 4 Kaggle CPUs; training labels 20,000--60,000; evaluation labels 4,000/month. Label counts are not human review-time measurements.
- **Limit:** these are clean-input reliability numbers on one deterministic sample from one release. They do **not** validate poisoning persistence, recovery, transfer from BODMAS, or any defense.

## 6. T08 synthetic regression-monitoring evaluation (completed)

**Run:** Kaggle kernel `profshakil/poisoning-the-loop-t08-monitoring`, using the T07 monthly recall mean (0.9627) and SD (0.00722) as the baseline. Synthetic trajectories: 24 months, six baseline months, step decrease at synthetic month 11; 20,000 calibration runs; 2,000 evaluation runs; 144 scenario cells; average precision/false-alarm calibration target 5% family-wise.

- **Monitors:** Shewhart, EWMA and CUSUM; calibrated limits in baseline-SD units were 2.758, 1.119 and 4.069. On clean no-shift trajectories the false-alarm rates were **4.50% / 4.55% / 4.90%**, near the 5% target.
- **Detection at full coverage, no label delay:** for a 0.02 recall decrease, 3-month detection was **93.35% / 97.55% / 98.25%** (Shewhart/EWMA/CUSUM), median delay 0/1/1 months; at 0.05, ~**98.5--98.7%** and median 0 months; at 0.10, ~**98.6--99.0%**.
- **Coverage loss:** for CUSUM at a 0.02 decrease, reducing label coverage to 50% cut 3-month detection to **58.7%**, 6-month to 85.8%, and 12-month to 98.9%, with median delay 3 months and mean 12.09 unavailable months (50.4% of the 24-month window). Coverage 50% also lowered no-shift alarms to 1.75% because fewer months were evaluable. No month in the real T07 data was unavailable.
- **Label delay:** for CUSUM at a 0.05 decrease with full coverage, median detection delay was **0 / 1 / 2 months** with 0 / 1 / 2 months label delay; 3-month detection remained 98.5--99.0%. Delay postpones review; it does not improve detection.
- **Costs:** T07 monthly model fit/time and label counts are in `cost_table.csv`; T08 simulation took 5.1 s on Kaggle. Human review time was not measured and no prevention or recovery effect was tested.

## 7. Overall T08 gate reading

Calibration and denominators are traceable (T07 observed monthly values, clean-run calibration, 144 scenario cells, 2,000 runs/cell). Negative outcomes are retained: no localization, missed episodes, no advance warning or prevention, adaptive evasion and limited gate selectivity; monitoring is a review signal, not a defense guarantee. **T08 PASS** for the specified audit and simulation; no unsupported prevention or recovery claim is made.
