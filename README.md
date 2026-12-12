# Poisoning the Loop: Family-Specific Recall Loss in an Early-Deployment Windows Malware Detector

[Aggregate evaluation data, version 1.0.0](data/v1.0.0/) include monthly results, recurrence analyses, shared-calendar intervals and clean-stream comparisons. The dataset README defines the units and file contents.

The remaining directories contain the earlier replication materials. The original corpora are available from their providers.

## Repository layout

```
code/                    runners, analyses and shared modules
results/                 per-run result files (CSV, CSV.GZ, JSONL)
  _out10/, _out_final/   printed output of the analysis scripts
  baselines_eval/        baseline runs
  defense_eval/          insertion-time gate runs
  mech10/                mechanism controls, seeds 5-9
  mech10_verify/         re-run of two stored runs, used to check run_mech10.py
  seedpool/              seed-pool control runs, seeds 0-9
  unconstrained_pilot/   unconstrained-trigger runs
  models/                RF and HGB cross-architecture runs (rf/, hgb/, summary.csv)
  ember2024/             EMBER2024 clean evaluations and historical summary
requirements.lock.txt    exact package versions used for verification
```

## Setup

Python 3.13. Everything runs on CPU.

```
pip install -r requirements.lock.txt
```

With these versions, three clean and attacked BODMAS runs were regenerated from
the raw data and matched the stored results exactly.

## Data

Place the datasets under `./data/`:

- **BODMAS** (Yang et al., DLS 2021): `bodmas.npz` and `bodmas_metadata.csv`.
- **EMBER2024** (Joyce et al., KDD 2025) supplies the Win64 clean evaluation stream. The historical five-seed xmrig summary has unverified calendar coverage. The clean comparisons and their evidence tables are linked below.

The BODMAS malware binaries are available only from the dataset maintainers and
cannot be redistributed. `malware_static_validation.py` reads the disarmed
binaries from the maintainers' zip into memory only. It never writes them to disk
and never executes them.

## Running

Run the scripts from the repository root with `code/` on the import path. They
read and write `./figs`, so copy the stored results there first:

```
cp -r results figs
export PYTHONPATH=code        # PowerShell: $env:PYTHONPATH = "code"
python code/analyze_seedpool.py
```

The `analyze_*.py` scripts need no dataset: they recompute the summaries from the
stored per-run files, and their printed output is kept in `results/_out10/` and
`results/_out_final/` for comparison.

Runners save each run as soon as it finishes and skip finished runs on restart. A
file named `PAUSE` in the working directory stops a runner between runs.

Seeds 5-9 of the mechanism and seed-pool controls were added with
`code/run_queue_10seeds.ps1`. It first re-runs two stored runs with
`run_mech10.py` and stops unless they match exactly (`check_mech10_reproduces.py`).
`analyze_compare_5_10.py` reports every number at 5 and at 10 seeds side by side;
with seeds 0-4 it reproduces the earlier 5-seed results.

## Paper results and the scripts that produce them

| Paper result | Runner | Analysis | Stored results |
|---|---|---|---|
| Dirty-label baseline (RQ1) | `attack_naive.py` | | `attack_naive_*.csv` |
| Main result, 10 seeds (RQ2) | `run_seeds.py` | `analyze_all.py` | `results_seeds.csv` |
| Which selected samples matter, 10 seeds (RQ2) | `run_mech*.py`, `run_conf_control.py` (seeds 0-4); `run_mech10.py` (seeds 5-9) | `analyze_compare_5_10.py` | `mech_*.csv`, `conf_ben_seed*.csv`, `mech10/` |
| Injection-rate sweep, BODMAS (RQ2) | `run_sweep.py` | `analyze_policy_difference.py` | `sweep_*.csv` |
| Historical EMBER2024 summary (coverage unverified) | `ember2024_pipeline.py` (run on Kaggle) | | `ember2024/ember2024_5seed_xmrig.csv` |
| Unconstrained-trigger control (RQ2) | `run_unconstrained.py` | `analyze_unconstrained_pilot.py` | `unconstrained_pilot/` |
| Seed-pool controls, 10 seeds (RQ2) | `run_seedpool.py` | `analyze_seedpool.py`, `analyze_seedpool_checks.py`, `analyze_seedpool_seeds.py`, `analyze_compare_5_10.py` | `seedpool/`, `results_seedpool_summary.csv` (`_5seeds.csv`: earlier 5-seed version) |
| Mixed selection policy (RQ2) | `run_volume_and_seeds.py` | | `results_mixed_policy.csv` |
| Baselines and episode threshold (RQ3) | `run_baselines.py` | `analyze_baselines.py`, `analyze_threshold_sensitivity.py` | `baselines_eval/`, `results_baselines_*.csv`, `results_threshold_*.csv` |
| Family sweep and volume intervention (RQ4) | `run_family_sweep.py`, `run_volume_and_seeds.py` | `plot_family_sweep.py` | `results_family_sweep*.csv`, `results_volume_intervention.csv` |
| Cross-architecture, network (RQ5) | `attack_smart_mlp.py`, `attack_native_mlp.py` | | `attack_mlp_*.csv`, `attack_native_mlp_*.csv` |
| Cross-architecture, RF and HGB (RQ5) | `run_models.py --model rf\|hgb` | | `models/rf/`, `models/hgb/`, `models/summary.csv` |
| Insertion-time gates | `run_defense_eval.py` | `analyze_defense_eval.py` | `defense_eval/`, `results_defense_eval_*.csv` |
| Monthly natural-vs-stamped check | `run_backdoor_probe.py`, `run_probe_defender.py` | `analyze_probe_defender.py` | `results_backdoor_probe.csv`, `results_probe_defender*.csv` |
| Localization, 10 seeds | `run_localize.py` | `analyze_localize.py`, `analyze_localize_all.py` | `results_localize_*.csv` |
| Realizability | `problem_space_validation.py`, `malware_static_validation.py`, `run_ablation_malware_trigger.py` | | `malware_static_validation_results.csv`, `results_ablation_malware_trigger.csv` |
| Android clean-reference limitation | `run_lamda.py` | | `lamda_*` |

## Shared modules

| Module | Purpose |
|---|---|
| `attack_smart.py` | Data loading, SHAP-guided trigger, realizable-field allowlist and the retraining loop |
| `attack_smart_mech.py` | `attack_smart.py` with selection logging and the control policies |
| `cade_defense.py` | CADE-style contrastive autoencoder gate |
| `attack_vs_cade.py`, `attack_vs_iforest.py` | Single-configuration gate runs, superseded by `run_defense_eval.py` |
| `mlp_classifier.py` | MLP classifier and native-MLP trigger |
| `ember_features_reference.py` | EMBER feature extractor, copied from github.com/elastic/ember under that project's license |

## Exploratory scripts

These were used to check the data and the setup before the main experiments and
do not produce numbers reported in the paper: `bodmas_smoke_test.py`,
`adaptation_loops.py`, `investigate_jan_spike.py` and `diag_margin.py`.

## Notes

- The per-sample malware table holds SHA-256 hashes and numbers only.
- Random seeds are fixed in every runner.

## EMBER2024 clean deployment-hold follow-up

[Observed next-month outcomes](results/ember2024/clean_hold_next_month.csv) gives the paired confusion counts and hold-minus-promotion differences in percentage points. Select rows with `phase=evaluation` to reproduce the six manuscript comparisons. The two January 2024 outcomes belong to development.

[Holds without next-month outcomes](results/ember2024/clean_hold_followup_unobserved.csv) lists the three December 2024 decisions for which the stream ended before follow-up.

## Secondary analyses and clean references

- [LAMDA clean-model recall and monthly support](results/lamda_clean_reference_audit.csv)
- [Five-seed secondary estimates and unadjusted intervals](results/secondary_five_seed_precision.csv)
- [Separate five-seed block contrasts](results/secondary_seed_block_audit.csv)
- [Mechanism arms and their clean references](results/bodmas_mechanism_reference_audit.csv)

## EMBER2024 clean comparisons

The historical xmrig summary does not establish the eleven-month exposure endpoint. The following files describe clean-stream measurements.

- [clean cost paired seed effects](results/ember2024/clean_cost_paired_seed_effects.csv)
- [clean filter paired seed effects](results/ember2024/clean_filter_paired_seed_effects.csv)
- [clean filter wacatac paired recall](results/ember2024/clean_filter_wacatac_paired_recall.csv)
- [clean filter family verification](results/ember2024/clean_filter_family_verification.csv)
- [clean cost deployment decision audit](results/ember2024/clean_cost_deployment_decision_audit.csv)
