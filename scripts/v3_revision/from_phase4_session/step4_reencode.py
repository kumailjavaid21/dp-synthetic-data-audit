# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/step4_reencode.py --project-root D:\myproject
"""Phase 1 - Step 4: continuous-target fix via PUBLIC age bands.

Re-encodes the three continuous age targets (acs_pums AGEP, uci_bank_marketing
age, uci_heart_disease age) with FIXED, pre-declared public band edges (in
years), applied identically to members, non-members, and cached synthetic data,
then re-runs the member-vs-non-member 1-NN AIA across the full grid using CACHED
synth only. Writes a new per-cell CSV to outputs_v3/phase1/step4_5/.

Faithful to the original harness (scripts/analysis_10e.py, analysis_11_track_a.py):
  - subsample train/test to n = min(len_tr, len_te, 5000), random_state=seed
  - synth capped to 5000 rows via np.random.default_rng(seed).choice (first draw)
  - feature cols = common cols minus the age column minus label cols
  - brute-force 1-NN; balanced_accuracy on each side; adv = bal_mem - bal_non
Only the TARGET encoding changes (continuous -> public band), nothing else.
"""
from __future__ import annotations
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
from dp_tabaudit.datasets import get_dataset

OUT = REPO / "outputs_v3" / "phase1" / "step4_5"
OUT.mkdir(parents=True, exist_ok=True)
GRID = REPO / "outputs_v2" / "grid"

# ---- PUBLIC, pre-declared age band edges (years). NOT derived from data. ----
AGE_EDGES = [25, 35, 45, 55, 65]            # -> bands <=24,25-34,35-44,45-54,55-64,>=65
AGE_LABELS = ["<=24","25-34","35-44","45-54","55-64",">=65"]

AFFECTED = [("acs_pums","AGEP"), ("uci_bank_marketing","age"), ("uci_heart_disease","age")]
GENERATORS = ["dp_aim","mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"]
EPSILONS   = [0.5,1.0,2.0,3.0,5.0]
SEEDS      = [11,22,33,44,55]
KNN_CAP    = 5000
N_MATCH    = 5000

def band_encode(x):
    v = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    return np.digitize(v, AGE_EDGES, right=False).astype(np.int64)   # 0..5

def _brute_1nn_predict(X_syn, y_syn, X_query, batch=500):
    n_q = X_query.shape[0]; preds = np.empty(n_q, dtype=y_syn.dtype)
    syn_sq = (X_syn*X_syn).sum(axis=1)
    for i in range(0, n_q, batch):
        j = min(i+batch, n_q); q = X_query[i:j]
        d = (q*q).sum(axis=1, keepdims=True) + syn_sq[None,:] - 2*(q @ X_syn.T)
        preds[i:j] = y_syn[np.argmin(d, axis=1)]
    return preds

from sklearn.metrics import balanced_accuracy_score

_cache = {}
def load_splits(ds, seed):
    if ds not in _cache:
        d = get_dataset(ds); _cache[ds] = (d.load_train(), d.load_test())
    tr, te = _cache[ds]
    n = min(N_MATCH, len(tr), len(te))
    return (tr.sample(n=n, random_state=seed).reset_index(drop=True),
            te.sample(n=n, random_state=seed).reset_index(drop=True))

def run_cell(ds, col, gen, eps, seed):
    sp = GRID / ds / gen / f"eps{eps}" / f"seed{seed}" / "synth.csv"
    if not sp.exists():
        return {"status":"missing_synth"}
    synth = pd.read_csv(sp)
    if col not in synth.columns:
        return {"status":"missing_col_in_synth"}
    tr, te = load_splits(ds, seed)
    # non-finite check on the age column of synth (privbayes/ctgan low-eps)
    syn_age = pd.to_numeric(synth[col], errors="coerce").to_numpy(dtype=float)
    n_nonfinite_age = int((~np.isfinite(syn_age)).sum())
    y_mem = band_encode(tr[col]); y_non = band_encode(te[col]); y_syn = band_encode(synth[col])
    feat = [c for c in tr.columns if c in te.columns and c in synth.columns
            and c != col and str(c).lower() not in {"target","target_bin","label","y"}]
    if not feat: return {"status":"no_features"}
    X_mem = tr[feat].astype(np.float32).to_numpy()
    X_non = te[feat].astype(np.float32).to_numpy()
    X_syn = synth[feat].astype(np.float32).to_numpy()
    # non-finite in features -> would corrupt 1-NN; record and skip like a failed cell
    n_nonfinite_feat = int((~np.isfinite(X_syn)).sum())
    if n_nonfinite_feat > 0:
        return {"status":"nonfinite_synth_features","n_nonfinite_feat":n_nonfinite_feat,
                "n_nonfinite_age":n_nonfinite_age}
    rng = np.random.default_rng(seed)
    if X_syn.shape[0] > KNN_CAP:
        idx = rng.choice(X_syn.shape[0], size=KNN_CAP, replace=False)
        X_syn = X_syn[idx]; y_syn = y_syn[idx]
    if X_syn.shape[0] < 2 or len(np.unique(y_syn)) < 2:
        return {"status":"degenerate_synth_labels","n_syn_classes":int(len(np.unique(y_syn)))}
    pred_mem = _brute_1nn_predict(X_syn, y_syn, X_mem)
    pred_non = _brute_1nn_predict(X_syn, y_syn, X_non)
    bal_mem = float(balanced_accuracy_score(y_mem, pred_mem))
    bal_non = float(balanced_accuracy_score(y_non, pred_non))
    n_pred_classes_mem = int(len(np.unique(pred_mem)))
    n_pred_classes_non = int(len(np.unique(pred_non)))
    out = {"status":"ok","bal_mem":bal_mem,"bal_non":bal_non,
           "aia_advantage":bal_mem-bal_non,
           "n_mem":int(len(y_mem)),"n_non":int(len(y_non)),
           "n_classes":int(len(np.union1d(y_mem,y_non))),
           "n_syn_classes":int(len(np.unique(y_syn))),
           "n_pred_classes_mem":n_pred_classes_mem,
           "n_pred_classes_non":n_pred_classes_non,
           "n_nonfinite_age":n_nonfinite_age}
    # per-band support (member side) for interpretability
    for b in range(len(AGE_LABELS)):
        out[f"supp_mem_{AGE_LABELS[b]}"] = int((y_mem==b).sum())
        out[f"supp_non_{AGE_LABELS[b]}"] = int((y_non==b).sum())
    return out

rows = []
for ds, col in AFFECTED:
    for gen in GENERATORS:
        for eps in EPSILONS:
            for seed in SEEDS:
                r = run_cell(ds, col, gen, eps, seed)
                r.update({"dataset":ds,"sensitive_attr":col,"generator":gen,
                          "epsilon":eps,"seed":seed,"reencoded":True,
                          "encoding":"public_age_bands"})
                rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(OUT / "step4_reencoded_aia.csv", index=False)

ok = df[df.status=="ok"]
print("Re-encoded cells attempted:", len(df), " ok:", len(ok))
print("\nstatus counts:\n", df.status.value_counts().to_string())
print("\nper (dataset, generator) OK-cell counts & missing/nonfinite:")
g = df.groupby(["dataset","generator","status"]).size().unstack(fill_value=0)
print(g.to_string())

print("\nPER-BAND SUPPORT (median over OK cells, member side):")
for ds,col in AFFECTED:
    s = ok[ok.dataset==ds]
    if not len(s): print(f"  {ds} {col}: no ok cells"); continue
    supp = {lab:int(s[f'supp_mem_{lab}'].median()) for lab in AGE_LABELS}
    print(f"  {ds:20s} {col:5s} n_side(med)={int(s.n_mem.median())}  bands(med)={supp}")

print("\nSanity: bal/adv summary of re-encoded OK cells per dataset")
for ds,col in AFFECTED:
    s = ok[ok.dataset==ds]
    if not len(s): continue
    print(f"  {ds:20s} bal_mem med={s.bal_mem.median():.3f} bal_non med={s.bal_non.median():.3f} "
          f"adv med={s.aia_advantage.median():+.4f} mean={s.aia_advantage.mean():+.4f} "
          f"frac_adv0={(s.aia_advantage==0).mean():.3f} "
          f"n_pred_classes_mem med={int(s.n_pred_classes_mem.median())}")
print("\nwrote:", OUT / "step4_reencoded_aia.csv")
