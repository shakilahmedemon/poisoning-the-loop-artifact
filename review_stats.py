"""Recompute seed effects and clean-stream comparisons from monthly measurements."""
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent / 'review'


def read(name):
    with (BASE / (name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def trajectories(monthly):
    gaps = defaultdict(list)
    for v, family, month, policy, seed, n, gap, lo, hi in monthly:
        gaps[v, family, policy, str(seed)].append(float(gap))
    rates = defaultdict(list)
    for r in read('trajectory_rates'):
        rates[tuple(r[k] for k in ('variant', 'family', 'policy', 'seed'))].append(r)
    if set(rates) != set(gaps):
        raise ValueError('Trajectory groups differ')
    out = []
    dates = [f'2019-{i:02}' for i in range(9, 13)] + [f'2020-{i:02}' for i in range(1, 10)]
    for key, rows in rates.items():
        if [r['month'] for r in rows] != dates:
            raise ValueError(key)
        def aut(field):
            x = [float(r[field]) for r in rows]
            return (sum(x) - (x[0] + x[-1]) / 2) / (len(x) - 1)
        x = gaps[key]
        h = next((i for i, gap in enumerate(x) if gap <= .15), len(x))
        affected = sum(gap > .15 for gap in x)
        inert = mean(float(r['clean_natural']) - float(r['clean_evaluated']) for r in rows[-9:])
        out.append([*key, h, max(0, *x[:h+1]), mean(x), affected, int(0 < h < affected), inert,
                    aut('exposed_f1') - aut('clean_f1'), aut('exposed_natural') - aut('clean_natural')])
    return out


FIELDS = 'tp fn tn fp family_tp family_fn'.split()
PAIRS = [('tp', 'fn'), ('fp', 'tn'), ('family_tp', 'family_fn')]


def change(a, b, index):
    pos, neg = PAIRS[index]
    x, y = int(a[pos]), int(a[neg])
    u, v = int(b[pos]), int(b[neg])
    if min(x, y, u, v) < 0 or x + y != u + v or x + y == 0:
        raise ValueError('Invalid counts or denominator mismatch')
    return 100 * (x - u) / (x + y)


def clean_tables():
    seeds = list('01234')
    policies = ['random', 'uncertainty']
    months = [f'2024-{m:02}' for m in range(2, 13)]
    dates = ['2023-10', '2023-11', '2023-12', '2024-01'] + months
    rows = read('clean_cost')
    cost = {(r['seed'], r['policy'], r['arm'], r['month']): r for r in rows}
    arms = ['ordinary', 'matched_promote', 'clean_hold']
    if len(cost) != len(rows) or set(cost) != set(product(seeds, policies, arms, dates)):
        raise ValueError('Invalid clean cost grid')
    effects, events = [], []
    for a, b in [(arms[0], arms[1]), (arms[1], arms[2]), (arms[0], arms[2])]:
        for s, p in product(seeds, policies):
            values = [mean(change(cost[s,p,a,m], cost[s,p,b,m], i) for m in months) for i in range(2)]
            effects.append([s, p, *values, a + ' to ' + b])
    for s, p in product(seeds, policies):
        earlier = 0
        for m, nxt in zip(dates, dates[1:]):
            if cost[s,p,'clean_hold',m]['decision'] != 'hold':
                continue
            a, b = cost[s,p,'clean_hold',nxt], cost[s,p,'matched_promote',nxt]
            counts = [int(r[k]) for r in (a,b) for k in FIELDS]
            events.append([s, p, m, earlier, nxt, a['phase'], *counts,
                           *(change(a,b,i) for i in [0,2,1]), int(a['fp']) - int(b['fp'])])
            earlier += 1
    rows = read('clean_filter')
    filt = {(r['seed'],r['arm'],r['month']): r for r in rows}
    controls = ['unfiltered', 'random_removal']
    arm = 'severi_fixed_discard'
    if len(filt) != len(rows) or set(filt) != set(product(seeds, controls + [arm], months)):
        raise ValueError('Invalid clean filter grid')
    overall, family = [], []
    for s, c in product(seeds, controls):
        values = [mean(change(filt[s,arm,m], filt[s,c,m], i) for m in months) for i in range(3)]
        overall.append([s,c,*values[:2]])
        family.append([s,c,values[2]])
    return {'clean_cost_paired_seed_effects': effects, 'clean_hold_next_month': events,
            'clean_filter_paired_seed_effects': overall, 'clean_filter_wacatac_paired_recall': family}
