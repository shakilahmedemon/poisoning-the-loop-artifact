#!/usr/bin/env python3
"""Main attack against other tree-ensemble defenders (BODMAS, constrained trigger, 1% injection).

The attacker keeps its LightGBM surrogate: the trigger is built exactly as in the
main experiments. Only the defender's classifier changes, so this measures
whether the backdoor carries over to another tree-ensemble family.

    rf    scikit-learn random forest, 300 trees
    hgb   scikit-learn histogram gradient boosting, 300 iterations, 63 leaves, lr 0.08

Per seed: clean_random, clean_uncertainty, random, uncertainty.
Each run is saved to figs/models/<model>/<family>__s<seed>__<arm>.csv (temp file,
then renamed). Finished runs are skipped; a file named PAUSE stops between runs.
"""
import argparse, contextlib, io, os, time
import numpy as np
import lightgbm as lgb
import attack_smart_mech as M

LGBM = lgb.LGBMClassifier
ARMS = [("clean_random", "random", False), ("clean_uncertainty", "uncertainty", False),
        ("random", "random", True), ("uncertainty", "uncertainty", True)]


def make(model, seed):
    if model == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, max_leaf_nodes=63, learning_rate=0.08,
                                          early_stopping=False, random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rf", "hgb"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--family", default="wacatac")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--max-runs", type=int, default=0)
    a = ap.parse_args()

    outdir = f"./figs/models/{a.model}"
    path = lambda s, arm: os.path.join(outdir, f"{a.family}__s{s}__{arm}.csv")
    todo = [(s, arm) for s in a.seeds for arm in ARMS if not os.path.exists(path(s, arm[0]))]
    print(f"{len(a.seeds) * len(ARMS) - len(todo)}/{len(a.seeds) * len(ARMS)} runs done [{a.model}]", flush=True)
    if not todo:
        return
    os.makedirs(outdir, exist_ok=True)

    X, y, meta, period = M.load_bodmas(a.data_dir)
    months = list(period.unique()); tm = 1
    idx = np.where(period.isin(months[:tm]).values)[0]
    trig_cache = {}

    def trigger(seed):
        if seed not in trig_cache:
            clf = LGBM(n_estimators=300, num_leaves=63, learning_rate=0.08, n_jobs=-1,
                       verbose=-1, random_state=seed).fit(X[idx], y[idx])
            with contextlib.redirect_stdout(io.StringIO()):
                trig_cache[seed] = M.build_trigger(clf, X[idx], y[idx], 8, constrained=True, seed=seed)
        return trig_cache[seed]

    session = 0
    for seed, (arm, strat, attack) in todo:
        if os.path.exists("./PAUSE") or (a.max_runs and session >= a.max_runs):
            print("[stopped] run the same command again to resume", flush=True)
            return
        t0 = time.time()
        trig = trigger(seed)
        # the loop in attack_smart_mech builds its classifier through lightgbm.LGBMClassifier
        lgb.LGBMClassifier = lambda **kw: make(a.model, kw.get("random_state", 0))
        try:
            df, _ = M.run(strat, attack, X, y, meta, period, months, tm, 0.05, 0.01, 4,
                          a.family, trig, seed=seed)
        finally:
            lgb.LGBMClassifier = LGBM
        df.insert(0, "arm", arm); df.insert(0, "seed", seed); df.insert(0, "model", a.model)
        tmp = path(seed, arm) + ".tmp"
        df.to_csv(tmp, index=False)
        os.replace(tmp, path(seed, arm))
        session += 1
        print(f"{a.model} s{seed} {arm} [{time.time() - t0:.0f}s]", flush=True)
    print("all requested runs done", flush=True)


if __name__ == "__main__":
    main()
