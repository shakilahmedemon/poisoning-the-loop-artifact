"""Read-only checks of the published aggregate release. Python 3.10+, no dependencies."""
import csv
import hashlib
import itertools
import math
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / 'data/v1.0.0'
if len(sys.argv) > 2:
    sys.exit("Usage: python verify_release.py [extracted_dataset_directory]")


def check(ok, message):
    if not ok:
        sys.exit(f"FAIL: {message}")


def read(name, base=DATA):
    with (base / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def keyed(name, fields, expected, base=DATA):
    rows = read(name, base)
    index = {tuple(row[k] for k in fields.split()): row for row in rows}
    check(len(rows) == len(index) and set(index) == set(expected), name + " grid or duplicates")
    return index


manifest = (DATA / "SHA256SUMS").read_bytes()
check(hashlib.sha256(manifest).hexdigest() == "a547c6c6255ac56c5a2a1bb4e3c910ea3b2e0bf59e764092ac6b10fcd2761d91", "unexpected v1.0.0 manifest")
for line in manifest.decode().splitlines():
    digest, filename = line.split()
    check(hashlib.sha256((DATA / filename).read_bytes()).hexdigest() == digest, filename)
print("PASS  8 CSV checksums (v1.0.0)")
policies = ["random", "uncertainty"]
groups = list(itertools.product(["V6/6", "V8/8", "V8/6"], ["wacatac", "sfone"], policies))
seeds = list(map(str, range(10)))
months = [f"2020-{i:02d}" for i in range(1, 10)]
keys = [g + (s,) for g in groups for s in seeds]
fields = "variant family policy seed"
metrics = keyed("seed_metrics", fields, keys)
monthly = keyed("monthly", fields + " month", [k + (m,) for k in keys for m in months])
rules = [("D0", "0.1"), ("D0", "0.15"), ("D0", "0.2"), ("D1", "0.15"), ("D2", "0.15")]
defs = keyed("definitions", fields + " rule delta", [k + r for k in keys for r in rules])
limits = keyed("shared_calendar", "variant family policy metric",
               [g + (m,) for g in groups for m in ["horizon", "affected", "recurrence_count"]])
for row in limits.values():
    check(float(row["lo"]) <= float(row["hi"]), row)
support = {}
for key in keys:
    series = [monthly[key + (m,)] for m in months]
    for row in series:
        n = int(row["n"])
        check(n > 0 and support.setdefault((row["family"],row["month"]), n) == n, row)
    for rule, delta in rules:
        hits = [float(r["gap"]) > float(delta) and (rule != "D2" or float(r["lo"]) > 0)
                for r in series if rule != "D1" or int(r["n"]) >= 100]
        horizon = next((i for i, hit in enumerate(hits) if not hit), len(hits))
        episodes = sum(hit and (not i or not hits[i-1]) for i, hit in enumerate(hits))
        expected = (horizon, int(episodes >= 2), sum(hits))
        targets = [defs[key + (rule, delta)]]
        if (rule, delta) == ("D0", "0.15"):
            targets.append(metrics[key])
        for row in targets:
            observed = tuple(int(row[k]) for k in ["horizon", "recurrent", "affected"])
            check(observed == expected, (key,rule,delta,observed,expected))
print("PASS  1,080 trajectory-months, 120 trajectories, 600 rule rows and 36 interval rows")
for variant in ["V6/6", "V8/8"]:
    for policy in policies:
        block = [metrics[variant, "wacatac", policy, s] for s in seeds]
        print(variant, "wacatac", policy, "mean horizon (months)", format(mean(int(r["horizon"]) for r in block), ".2f"))
for rule in ["D0","D1","D2"]:
    print("V6/6 wacatac random recurrent seeds", rule,
          sum(int(defs["V6/6","wacatac","random",s,rule,"0.15"]["recurrent"]) for s in seeds))
print("V6/6 maximum group mean absolute F1 AUT shift",
      format(max(mean(abs(float(metrics[g+(s,)]["f1_aut_shift"])) for s in seeds)
                 for g in groups if g[0]=="V6/6"), ".5f"))
events = [r for r in read("clean_hold_next_month") if r["phase"]=="evaluation"]
check(len(events)==6 and len({(r["policy"], r["seed"], r["outcome_month"]) for r in events})==6, "follow-up events")
for row in events:
    for pos, neg, field in [("tp","fn","recall"), ("family_tp","family_fn","family_recall"), ("fp","tn","fpr")]:
        pairs = [(int(row[a+pos]), int(row[a+neg])) for a in ["hold_", "promote_"]]
        (x,y),(u,v) = pairs
        check(x+y == u+v > 0 and math.isclose(100*(x-u)/(x+y),float(row[field+"_delta_pp"]),abs_tol=1e-8), row)
print("PASS  18 paired rate differences across six clean evaluation holds")
comparisons = ["ordinary to matched_promote","ordinary to clean_hold","matched_promote to clean_hold"]
cost = keyed("clean_cost_paired_seed_effects","seed policy comparison",itertools.product(seeds[:5],policies,comparisons))
for p in policies:
    print(p,"hold vs ordinary recall loss (pp)",format(mean(float(cost[s,p,comparisons[1]]["recall_loss_pp"]) for s in seeds[:5]),".3f"))
for file, endpoints in [("paired_seed_effects",["recall","fpr"]),("wacatac_paired_recall",["recall"])]:
    table = keyed("clean_filter_"+file,"seed comparator",itertools.product(seeds[:5],["unfiltered","random_removal"]))
    for endpoint in endpoints:
        values = [float(table[s,"random_removal"]["filter_minus_comparator_"+endpoint+"_pp"]) for s in seeds[:5]]
        print("Filter minus random removal (pp)",file,endpoint,format(mean(values),"+.3f"))

# The figure sources below travel with the repository, outside the frozen dataset.
sens = read("results_ablation_malware_trigger", ROOT / "results")
for policy, pair in zip(policies, [(6.0, 3.2), (1.2, 0.6)]):
    for label, target in zip(["full8", "six"], pair):
        points = [r for r in sens if r["family"] == "wacatac" and r["strategy"] == policy and r["variant"] == label]
        check(sorted(r["seed"] for r in points) == seeds[:5], "Figure 2 seeds")
        check(mean(int(r["horizon"]) for r in points) == target, "Figure 2 mean")
arms = "conf_ben_only random unc_ben_only uncertainty match_mal match_fam unc_mal_only".split()
audit = keyed("bodmas_mechanism_reference_audit", "arm seed", itertools.product(arms, seeds), ROOT / "results")
check(all(math.isfinite(float(r["mean_recall_gap"])) for r in audit.values()), "Figure 3 gaps")
print("PASS  Figure 2 means and seed coverage, Figure 3 coverage and finite values")
dates = [f"2024-{m:02d}" for m in range(2, 13)]
pair = ["clean_hold", "matched_promote"]
counts = keyed("figure_4", "month arm seed policy", itertools.product(dates, pair, ["0"], ["uncertainty"]), ROOT / "review")
for a,b,printed in [
    ("tp","fn",[0,0,-0.46,-0.07,-0.59,0.28,-0.54,0.07,-0.29,-0.15,-0.21]),
    ("fp","tn",[0,0,0.80,0.04,-0.32,-0.19,0.16,-0.04,0.27,-0.22,0.04]),
]:
    for month, target in zip(dates, printed):
        rows = [counts[month,arm,"0","uncertainty"] for arm in pair]
        (x,y),(u,v) = [(int(r[a]),int(r[b])) for r in rows]
        check(min(x,y,u,v) >= 0 and x+y == u+v > 0, (month,a,"denominator"))
        check(round(100*(x-u)/(x+y),2) == target, (month,a,"Figure 4"))
print("PASS  Figure 4 matches all 22 printed differences")
