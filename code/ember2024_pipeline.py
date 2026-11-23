# %% [markdown]
# # EMBER2024 replication for "Poisoning the Loop"
#
# Runs the clean-label backdoor attack + continual-retraining loop on **EMBER2024**
# (Joyce et al., KDD 2025), as a recent second dataset to replace the EMBER-2018 slice.
#
# **Design choices (match the paper's treatment of its second dataset):**
# - Windows **Win64** PE subset only (smaller than Win32: ~520k train + 120k test).
# - Feature version 3 ("thrember"), **2568 dims** -> the EMBER-v2 realizability allowlist
#   does not map, so we use the **unconstrained** SHAP/mode trigger (exactly as the paper
#   already does for EMBER).
# - Monthly periods from each sample's `first_submission_date` (VirusTotal first-seen).
# - Target family = a malicious family present with >= MIN_PER_MONTH samples in every month.
# - Reuses the paper's validated attack code (`attack_smart_mech.py`) so numbers are
#   consistent with the BODMAS pipeline. Upload that file as a Kaggle dataset (see README).
#
# **Kaggle setup:** Notebook > Settings > Accelerator = None (CPU), Internet = ON.
# First run with SEEDS=[0] and the default small subsample to validate end-to-end inside
# one 12h session, then scale up. Outputs land in /kaggle/working and must be saved as a
# dataset version to persist between sessions (see README).

# %% [markdown]
# ## 1. Install dependencies
# thrember (the EMBER2024 package), shap, lightgbm. huggingface_hub for selective download.

# %%
import sys, subprocess
def pip(*a): subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *a])
pip("git+https://github.com/FutureComputing4AI/EMBER2024.git")
pip("shap==0.46.0", "huggingface_hub")
pip("--force-reinstall", "--no-deps", "oscrypto==1.3.0")   # 1.3.0 has real OpenSSL-3.x FFI + version detection
pip("--force-reinstall", "--no-deps", "signify==0.8.1")    # has SignedPEFile in signify.authenticode (removed in 0.9.x); thrember needs it
import os, io, json, time, zipfile, contextlib
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings("ignore")   # silence sklearn/shap UserWarnings that flood the loop output
os.environ["PYTHONWARNINGS"] = "ignore"

# %% [markdown]
# ## 2. Download only the Win64 zips from Hugging Face and unzip
# (Avoids thrember.download_dataset(file_type="PE"), which also pulls Win32 + .NET = ~38 GB.)

# %%
from huggingface_hub import hf_hub_download
import shutil as _sh
os.environ.setdefault("HF_HOME", "/tmp/hf")   # keep HF cache off the small (21GB) /kaggle/working
for _d in ("/kaggle/working/_zips", "/kaggle/working/ember2024"):
    _sh.rmtree(_d, ignore_errors=True)         # clear any prior failed run
DATA = "/tmp/ember2024"                        # raw jsonl on the big scratch disk (~2.7TB free)
os.makedirs(DATA, exist_ok=True)
import glob as _glob
if _glob.glob(os.path.join(DATA, "*.jsonl")):
    print("raw jsonl already extracted, skipping download/unzip", flush=True)
else:
    for fn in ["Win64_train.zip", "Win64_test.zip"]:
        print("downloading", fn, flush=True)
        p = hf_hub_download(repo_id="joyce8/EMBER2024", filename=fn, repo_type="dataset",
                            local_dir="/tmp/_zips")
        with zipfile.ZipFile(p) as z:
            z.extractall(DATA)
        print("  extracted", fn, flush=True)
# PROBE: see what the extracted tree looks like (file names encode subset + file type + week)
for root, _, files in os.walk(DATA):
    for f in files[:5]:
        print(os.path.join(root, f))
    if files: break

# %% [markdown]
# ## 3. Vectorize raw features -> X_train.dat / y_train.dat (and test)
# Default label_type is malicious(1)/benign(0), which is what we want for y.
# We get family + date separately from read_metadata (same row order).

# %%
# safety net: only if an old signify still pulls oscrypto, neutralize its OpenSSL-3 version-detection raise
try:
    import glob as _g2
    _oscd = os.path.dirname(__import__("oscrypto").__file__)
    for _f in _g2.glob(_oscd + "/_openssl/_libcrypto_c*.py"):
        _s = open(_f).read()
        _bad = "raise LibraryNotFoundError('Error detecting the version of libcrypto')"
        if _bad in _s:
            _s = _s.replace(_bad, "version_match = __import__('re').match(r'(3\\.0\\.0)', '3.0.0')  # patched for OpenSSL3")
            open(_f, "w").write(_s); print("patched oscrypto version-detect in", _f, flush=True)
except ModuleNotFoundError:
    print("oscrypto not present (signify uses a modern backend) - no patch needed", flush=True)

import thrember, importlib, thrember.model
importlib.reload(thrember.model)   # restore original gather_feature_paths in case a prior in-kernel monkeypatch poisoned it (recursion)
# thrember's read_metadata and create_vectorized_features also process a 'challenge' subset we didn't
# download (gather_feature_paths would raise ValueError, or vectorize an empty 0-row memmap). Drop a tiny
# stub challenge .jsonl so a challenge file exists -- robust, no monkeypatching (an earlier monkeypatch
# recursed infinitely when this cell was re-run in the same kernel).
import glob as _gc
if not _gc.glob(os.path.join(DATA, "*challenge*.jsonl")):
    _tf = sorted(_gc.glob(os.path.join(DATA, "*test*.jsonl")))
    if _tf:
        _lines = []
        with open(_tf[0]) as _f:
            for _i, _ln in enumerate(_f):
                if _i >= 20:
                    break
                _lines.append(_ln)
        with open(os.path.join(DATA, "stub_Win64_challenge.jsonl"), "w") as _f:
            _f.writelines(_lines)
        print("wrote stub challenge jsonl (%d rows) so thrember doesn't choke on the absent subset" % len(_lines), flush=True)

t0 = time.time()
if os.path.exists(os.path.join(DATA, "X_train.dat")) and os.path.exists(os.path.join(DATA, "X_test.dat")):
    print("vectorized .dat already present, skipping create_vectorized_features", flush=True)
else:
    try:
        thrember.create_vectorized_features(DATA)   # writes X_{train,test}.dat then errors on the absent challenge subset
    except Exception as _ve:
        # thrember processes train, then test, then a 'challenge' subset we didn't download; it errors there
        # (empty gather -> 0-row memmap: "cannot mmap an empty file") AFTER the train/test .dat are written.
        if os.path.exists(os.path.join(DATA, "X_train.dat")) and os.path.exists(os.path.join(DATA, "X_test.dat")):
            print("create_vectorized_features raised on the absent challenge subset (", str(_ve)[:50],
                  ") - train/test vectors are written, continuing", flush=True)
        else:
            raise
print("vectorized in %.0f s" % (time.time() - t0), flush=True)
NDIM = thrember.PEFeatureExtractor().dim
print("feature dim =", NDIM)                        # expect 2568

# %% [markdown]
# ## 4. Build X, y, family, month — aligned — then concat train+test into one time stream

# %%
# Memory-frugal: open X_{train,test}.dat as LAZY memmaps (thrember's reader copies the whole
# 1.28M x 2568 matrix into RAM and OOMs Kaggle). Subsample on light metadata, then materialize
# only the selected rows.
metas = thrember.read_metadata(DATA)        # ONE call -> (train_meta, test_meta, challenge_meta)
Xmm, ys, fams, tss = {}, {}, {}, {}
for _i, _s in enumerate(("train", "test")):
    _y = np.array(np.memmap(os.path.join(DATA, f"y_{_s}.dat"), dtype=np.int32, mode="r")).reshape(-1).astype(np.int8)
    _N = _y.shape[0]
    Xmm[_s] = np.memmap(os.path.join(DATA, f"X_{_s}.dat"), dtype=np.float32, mode="r", shape=(_N, NDIM))  # stays on disk
    ys[_s] = _y
    _md = metas[_i].to_pandas()
    assert len(_md) == _N, (len(_md), _N)
    fams[_s] = _md["family"].fillna("").astype(str).to_numpy()
    _fsd = _md["first_submission_date"]
    tss[_s] = (pd.to_datetime(_fsd, unit="s", errors="coerce") if np.issubdtype(_fsd.dtype, np.number)
               else pd.to_datetime(_fsd, errors="coerce")).to_numpy()

src = np.array(["train"] * len(ys["train"]) + ["test"] * len(ys["test"]))
loc = np.concatenate([np.arange(len(ys["train"])), np.arange(len(ys["test"]))])
y   = np.concatenate([ys["train"], ys["test"]])
fam = np.concatenate([fams["train"], fams["test"]])
ts  = pd.to_datetime(np.concatenate([tss["train"], tss["test"]]))

keep = (~pd.isna(ts)) & (y != -1)          # labeled (0/1) and dated only
src, loc, y, fam, ts = src[keep], loc[keep], y[keep], fam[keep], ts[keep]
order = np.argsort(ts.values, kind="stable")
src, loc, y, fam, ts = src[order], loc[order], y[order], fam[order], ts[order]
period = pd.Series(pd.PeriodIndex(ts, freq="M"))
print("labeled+dated rows:", len(y), "| months:", sorted(period.astype(str).unique()), flush=True)
print("malware share: %.2f" % y.mean(), flush=True)

# %% [markdown]
# ## 5. Pick a target family present every month, subsample per month, materialize selected rows only

# %%
MIN_PER_MONTH = 50
MONTH_CAP = 4000          # cap non-target samples per month
months = sorted(period.unique())
mal = y == 1
cand = {}
for f in pd.unique(fam[mal]):
    if f == "":
        continue
    counts = [((fam == f) & mal & (period == m).values).sum() for m in months]
    if min(counts) >= MIN_PER_MONTH:
        cand[f] = int(np.sum(counts))
print("candidate target families (every-month >= %d):" % MIN_PER_MONTH,
      sorted(cand.items(), key=lambda kv: -kv[1])[:10], flush=True)
assert cand, "No family present every month; lower MIN_PER_MONTH or widen the window."
TARGET = "xmrig"   # confirmation run: a less-common family than expiro for a stronger backdoor
assert TARGET in cand, (TARGET, "not present every month; candidates:", list(cand))
print("TARGET family =", TARGET, flush=True)

rs = np.random.RandomState(0)
sel = []
for m in months:
    idx = np.where((period == m).values)[0]
    tgt = idx[(fam[idx] == TARGET) & (y[idx] == 1)]        # keep all target-family malware
    rest = idx[~((fam[idx] == TARGET) & (y[idx] == 1))]
    if MONTH_CAP and len(rest) > MONTH_CAP:
        rest = rs.choice(rest, size=MONTH_CAP, replace=False)
    sel.append(np.concatenate([tgt, rest]))
sel = np.sort(np.concatenate(sel))
src, loc, y, fam, period = src[sel], loc[sel], y[sel], fam[sel], period.iloc[sel].reset_index(drop=True)

print("materializing", len(sel), "selected rows from disk ...", flush=True)
X = np.empty((len(sel), NDIM), dtype=np.float32)
for _s in ("train", "test"):
    _m = src == _s
    if _m.any():
        X[_m] = np.asarray(Xmm[_s][loc[_m]], dtype=np.float32)
y = y.astype(np.int8)
meta = pd.DataFrame({"family": fam})
print("after subsample:", len(y), "rows | malware:", int((y == 1).sum()), "| X:", X.shape, flush=True)

# %% [markdown]
# ## 6. Load the paper's attack code
# attack_smart_mech.py sits in code/ in this repository. On Kaggle, upload it as a
# dataset (see README) -> /kaggle/input/<name>/.

# %%
CODE_CANDIDATES = [
    "attack_smart_mech.py",
    "code/attack_smart_mech.py",
    "/kaggle/input/poison-loop-code/attack_smart_mech.py",
    "/kaggle/input/poison-loop-code/code/attack_smart_mech.py",
]
code_path = next((p for p in CODE_CANDIDATES if os.path.isfile(p)), None)
if code_path is None:
    raise FileNotFoundError(
        "attack_smart_mech.py not found; place it in the working directory or code/, "
        "or upload it as a Kaggle dataset under /kaggle/input/poison-loop-code/."
    )
import importlib.util
spec = importlib.util.spec_from_file_location("M", code_path)
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
print("loaded attack code from", code_path)

# %% [markdown]
# ## 7. Run clean + attacked, both policies, over seeds (UNCONSTRAINED trigger)
# train_months=1 seed model; 4-month injection window; 1% injection; label rate 5%.

# %%
import lightgbm as lgb
SEEDS = list(range(5))           # 5 seeds for error bars
RATE  = 0.01
monthsL = list(period.unique())
idx0 = np.where(period.isin(monthsL[:1]).values)[0]
OUT = "/kaggle/working/ember2024_runs"; os.makedirs(OUT, exist_ok=True)   # tiny CSVs -> persisted-eligible & downloadable

def episodes(gaps, delta=0.15):
    h = 0
    for g in gaps:
        if g > delta: h += 1
        else: break
    depth = max([0.0] + list(gaps[:h+1])) if len(gaps) else 0.0
    return h, depth

def seed_metrics(seed, strat):
    c = pd.read_csv(os.path.join(OUT, f"{strat}__clean__s{seed}.csv"))
    a = pd.read_csv(os.path.join(OUT, f"{strat}__atk__s{seed}.csv"))
    m = c.merge(a, on="month", suffixes=("_c", "_a"))
    post = m[m["month"].isin(sorted(m["month"])[5:])]     # months after the 4-month window
    gap = (post["family_recall_watermarked_c"] - post["family_recall_watermarked_a"]).to_numpy()
    h, depth = episodes(gap)
    return float(np.nanmean(gap)), float(depth), int(h)

def trigger_for(seed):
    clf = lgb.LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.08,
                             n_jobs=-1, verbose=-1, random_state=seed).fit(X[idx0], y[idx0])
    with contextlib.redirect_stdout(io.StringIO()):
        return M.build_trigger(clf, X[idx0], y[idx0], 8, constrained=False, seed=seed)  # UNCONSTRAINED

rows = []
for seed in SEEDS:
    trig = trigger_for(seed)
    for strat in ("random", "uncertainty"):
        for attack in (False, True):
            tag = f"{strat}__{'atk' if attack else 'clean'}__s{seed}"
            fp = os.path.join(OUT, tag + ".csv")
            if os.path.isfile(fp):
                print("skip", tag, flush=True); continue
            t0 = time.time()
            df, _ = M.run(strat, attack, X, y, meta, period, monthsL, 1, 0.05, RATE, 4,
                          TARGET, trig, seed=seed)
            df.insert(0, "tag", tag)
            df.to_csv(fp, index=False)
            print(tag, "[%.0fs]" % (time.time() - t0), flush=True)
    # per-seed result: printed compactly (watchdog captures to local) and saved incrementally
    rg = seed_metrics(seed, "random"); ug = seed_metrics(seed, "uncertainty")
    rows.append(dict(seed=seed, policy="random", mean_gap=rg[0], depth=rg[1], horizon=rg[2]))
    rows.append(dict(seed=seed, policy="uncertainty", mean_gap=ug[0], depth=ug[1], horizon=ug[2]))
    print("SEED_RESULT seed=%d | random gap=%.4f depth=%.4f horizon=%d | uncertainty gap=%.4f depth=%.4f horizon=%d"
          % (seed, rg[0], rg[1], rg[2], ug[0], ug[1], ug[2]), flush=True)
    pd.DataFrame(rows).to_csv("/kaggle/working/ember2024_seed_results.csv", index=False)  # incremental save after each seed
print("runs done ->", OUT, flush=True)

# %% [markdown]
# ## 8. Summarize: per-policy mean post-window gap, depth, horizon (attacked vs clean)

# %%
summary = pd.DataFrame(rows)
summary.to_csv("/kaggle/working/ember2024_summary.csv", index=False)
print("FINAL SUMMARY (mean over %d seeds):" % len(SEEDS), flush=True)
print(summary.groupby("policy")[["mean_gap", "depth", "horizon"]].mean(), flush=True)
# Compare to BODMAS: random should show a gap; the question is whether uncertainty erodes it
# (the "neither helps on EMBER" contrast). This tells you if EMBER2024 reproduces that finding.
