# T07 protocol execution log

**Status:** executed on Kaggle under the approved T04 protocol.
**Kernel:** `profshakil/poisoning-the-loop-t07-clean-stream-reliability`.
**Approval:** author message 2026-12-17; protocol SHA-256 `1bca438ffa72018463b8ff91713403c3b0caa1f0d2e953c76084de06ea26d8aa`.

## Cohort and chronology

- New sample: 64000 records; {'2023-09': 4000, '2023-10': 4000, '2023-11': 4000, '2023-12': 4000, '2024-01': 4000, '2024-02': 4000, '2024-03': 4000, '2024-04': 4000, '2024-05': 4000, '2024-06': 4000, '2024-07': 4000, '2024-08': 4000, '2024-09': 4000, '2024-10': 4000, '2024-11': 4000, '2024-12': 4000}.
- Prior 64,000-record sample excluded; new-sample digest `1f18aab7857134627bb95740f78fcf1354aefc1bba096d1db9e766f1fcb46192`; overlap `0`.
- Initial training: ['2023-09', '2023-10', '2023-11', '2023-12', '2024-01']; evaluation: ['2024-02', '2024-03', '2024-04', '2024-05', '2024-06', '2024-07', '2024-08', '2024-09', '2024-10', '2024-11', '2024-12'].
- No primary evaluation month had missing labels; all reported months contained both classes: True.

## Model and metrics

- Model: LightGBM(n_estimators=100, random_state=0, n_jobs=4, default leaves/learning_rate); threshold 0.5; single model seed 0.
- Past-only expanding-window fitting: for each evaluation month, the model was fitted only on earlier sample months; the current month's labels were used only after scoring.
- Metrics: confusion counts, precision, recall, F1, FPR, PR-AUC; family-level recall for families with positive support, with a support-weighted macro over families with at least 20 positive records in that month.
- Record-level bootstrap: 2000 draws within month, seed 20261217.
- Family rows: 2021; eligible (support >=20) rows: 83.

## Deviations

- No threshold tuning, test-month fitting, or post-hoc family exclusion was performed.
- Validation is on one new deterministic 64,000-record sample from one EMBER2024 Win64 release; it is not an independent dataset and not a poisoning-persistence test.