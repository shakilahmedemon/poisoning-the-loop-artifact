import argparse
import csv
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

SUPPORT = (20, 50, 100)
COVERAGE = (0.5, 1.0)
DELAYS = (0, 1, 2)
DROPS = (0.00, 0.05, 0.10)
MONITORS = ("monthly", "ewma")
BASE_RECALL = 0.90
MONTHS = 12
FIRST_SHIFT = 7
EVAL_START = 7
EVAL_END = 10
ALPHA = 0.05
WEIGHT = 0.30
PILOT_SEED = 2026122301
FINAL_SEED = 2026122302


def simulate(rng, runs, support, coverage, delay, drop):
    probability = np.full(MONTHS, BASE_RECALL)
    probability[FIRST_SHIFT - 1:] -= drop
    counts = rng.binomial(support, probability, size=(runs, MONTHS))
    visible = rng.random((runs, MONTHS)) < coverage
    residual = BASE_RECALL - counts / support
    monthly = np.full((runs, MONTHS), np.nan)
    ewma = monthly.copy()
    state = np.zeros(runs)
    for scored in range(MONTHS - delay):
        available = visible[:, scored]
        arrived = scored + delay
        errors = residual[available, scored]
        state[available] = WEIGHT * errors + (1 - WEIGHT) * state[available]
        monthly[available, arrived] = errors
        ewma[available, arrived] = state[available]
    window = slice(EVAL_START - 1, EVAL_END)
    return {"monthly": monthly[:, window], "ewma": ewma[:, window]}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def execute(pilot, output):
    started = perf_counter()
    rng = np.random.default_rng(PILOT_SEED if pilot else FINAL_SEED)
    calibration_n, assessment_n = (200, 100) if pilot else (20000, 5000)
    settings = [(50, 1.0, 1)] if pilot else list(product(SUPPORT, COVERAGE, DELAYS))
    drops = (0.0, 0.10) if pilot else DROPS
    calibration, assessment = [], []
    for support, coverage, delay in settings:
        group = {"monthly_positives": support, "coverage": coverage, "delay_months": delay}
        streams = simulate(rng, calibration_n, support, coverage, delay, 0)
        thresholds = {}
        for monitor, scores in streams.items():
            maxima = np.max(np.nan_to_num(scores, nan=-np.inf), axis=1)
            threshold = float(np.quantile(maxima, 1 - ALPHA, method="higher"))
            thresholds[monitor] = threshold
            calibration.append(dict(group, monitor=monitor, runs=calibration_n,
                                    threshold=threshold, exceedances=int((maxima > threshold).sum())))
        for drop in drops:
            streams = simulate(rng, assessment_n, support, coverage, delay, drop)
            for monitor, scores in streams.items():
                alerts = scores > thresholds[monitor]
                alarmed = alerts.any(axis=1)
                inconclusive = np.isnan(scores).all(axis=1)
                alert_offsets = np.argmax(alerts[alarmed], axis=1)
                assessment.append(dict(
                    group, monitor=monitor, recall_drop=drop, runs=assessment_n,
                    alarmed_runs=int(alarmed.sum()), alarm_probability=float(alarmed.mean()),
                    no_alarm_runs=int((~alarmed).sum()), inconclusive_runs=int(inconclusive.sum()),
                    total_alerts=int(alerts.sum()), scored_checks=int(np.isfinite(scores).sum()),
                    possible_checks=assessment_n * scores.shape[1],
                    median_offset_among_alarmed=(
                        float(np.median(alert_offsets)) if len(alert_offsets) else "")
                ))
    expected = (2, 4) if pilot else (36, 108)
    if (len(calibration), len(assessment)) != expected:
        raise RuntimeError("Unexpected run matrix size")
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "calibration.csv", calibration)
    write_csv(output / "assessment.csv", assessment)
    run_metadata = dict(
        configuration="option-c-1.0.0", mode="pilot" if pilot else "final",
        rng_seed=PILOT_SEED if pilot else FINAL_SEED, numpy_version=np.__version__,
        calibration_rows=len(calibration), assessment_rows=len(assessment),
        run_seconds=perf_counter() - started
    )
    (output / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    print(json.dumps(run_metadata))


def main():
    parser = argparse.ArgumentParser(description="Synthetic defender monitoring assessment")
    parser.add_argument("--mode", choices=("pilot", "final"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    execute(args.mode == "pilot", args.output)


if __name__ == "__main__":
    main()

