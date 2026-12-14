"""Regenerate the published BODMAS interval and endpoint tables from paired differences."""
import csv
import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from review_stats import clean_tables, trajectories

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'data/v1.0.0'
POLICIES = ('random', 'uncertainty')
COLUMNS = list(itertools.product(POLICIES, range(10)))
MONTHS = [f'2020-{m:02}' for m in range(1, 10)]
GROUPS = list(itertools.product(('V6/6', 'V8/6', 'V8/8'), ('sfone', 'wacatac')))


def load():
    blocks = defaultdict(list)
    with (ROOT / 'review/paired_differences.csv').open(newline='') as f:
        rows = csv.reader(f)
        if next(rows) != ['variant', 'family', 'month'] + [p + str(s) for p, s in COLUMNS]:
            raise ValueError('Unexpected column order')
        for v, family, month, *values in rows:
            if len(values) != 20 or not set(values) <= {'-1', '0', '1'}:
                raise ValueError('Invalid paired differences')
            blocks[v, family, month].append(list(map(int, values)))
    if set(blocks) != {(*g, m) for g in GROUPS for m in MONTHS}:
        raise ValueError('Calendar mismatch')
    return blocks


def sample(rng, matrix, count):
    # One multinomial frequency vector per resample, shared across all columns.
    n = len(matrix)
    prob = np.full(n, 1 / n)
    chunks = []
    for i in range(0, count, 64):
        weights = rng.multinomial(n, prob, size=min(64, count - i))
        chunks.append(weights @ matrix / n)
    return np.concatenate(chunks)


def endpoints(hit):
    horizon = hit.cumprod(axis=-1).sum(axis=-1)
    affected = hit.sum(axis=-1)
    recurrent = (horizon > 0) & (affected > horizon)
    return horizon, recurrent, affected


def regenerate():
    blocks = load()
    rng = np.random.default_rng(2027)
    monthly, definitions, shared = [], [], []
    for v, family in GROUPS:
        means, lower, sizes, draws = [], [], [], []
        for month in MONTHS:
            x = np.asarray(blocks[v, family, month], dtype=np.int64)
            point = x.mean(axis=0)
            lo, hi = np.quantile(sample(rng, x, 10000), [.025, .975], axis=0)
            draws.append(sample(rng, x, 2000))
            means.append(point)
            sizes.append(len(x))
            lower.append(lo)
            for j, (policy, seed) in enumerate(COLUMNS):
                monthly.append([v, family, month, policy, seed, len(x), point[j], lo[j], hi[j]])
        gaps = np.stack(means, axis=-1)
        for rule, delta in [('D0', .1), ('D0', .15), ('D0', .2), ('D1', .15), ('D2', .15)]:
            hit = gaps > delta
            if rule == 'D1':
                hit = hit[:, np.array(sizes) >= 100]
            if rule == 'D2':
                hit &= np.stack(lower, axis=-1) > 0
            for j, (h, r, a) in enumerate(zip(*endpoints(hit))):
                definitions.append([v, family, *COLUMNS[j], rule, delta, h, int(r), a])
        for i, policy in enumerate(POLICIES):
            hit = np.stack(draws, axis=-1)[:, i*10:(i+1)*10, :] > .15
            h, r, a = endpoints(hit)
            for name, stat in [('horizon', h.mean(1)), ('recurrence_count', r.sum(1)), ('affected', a.mean(1))]:
                shared.append([v, family, policy, name, *np.quantile(stat, [.025, .975])])
    return {'monthly': monthly, 'definitions': definitions, 'shared_calendar': shared}


def compare(name, rows):
    with (SOURCE / (name + '.csv')).open(newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        for line, (actual, expected) in enumerate(zip(rows, reader, strict=True), 2):
            for field, x, y in zip(header, actual, expected, strict=True):
                if str(x) == y or (not isinstance(x, str) and math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12)):
                    continue
                raise ValueError(f'{name}:{line} {field} regenerated {x}, archived {y}')
    print(f'PASS  {name}.csv  {len(rows)} rows')
    return header


if __name__ == '__main__':
    if len(sys.argv) > 2:
        sys.exit('Usage: python reproduce_intervals.py [new_output_directory]')
    tables = regenerate()
    tables["seed_metrics"] = trajectories(tables["monthly"])
    tables.update(clean_tables())
    headers = {k: compare(k, rows) for k, rows in tables.items()}
    if len(sys.argv) == 2:
        out = Path(sys.argv[1])
        out.mkdir(exist_ok=False)
        for name, rows in tables.items():
            with (out / (name + '.csv')).open('x', newline='') as f:
                csv.writer(f, lineterminator='\n').writerows([headers[name], *rows])
