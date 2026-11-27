# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/aia_investigate.py --project-root D:\myproject
"""READ-ONLY investigation of exact-zero Adv_AIA. Does not modify any project file."""
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import numpy as np, pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)

BASE = _bdma_paths.path(r"D:\myproject\outputs_v2\exhibits_8b")
FLAGGED = ["uci_bank_marketing", "acs_pums", "uci_dropout", "uci_heart_disease"]

# Load the two 1-NN per-cell tables and harmonise column names
e = pd.read_csv(BASE + r"\10E_dp_grid_aia.csv")      # adult, bank, acs
a = pd.read_csv(BASE + r"\11TA_dp_grid_aia.csv")     # oulad, dropout, heart
e = e.rename(columns={"n_classes_synth": "n_classes"})
cols = ["dataset","generator","epsilon","seed","sensitive_attr","bal_mem","bal_non","aia_advantage","n_classes"]
df = pd.concat([e[cols], a[cols]], ignore_index=True)
df = df[df["dataset"].isin(FLAGGED)].copy()

print("TOTAL 1-NN cells for flagged datasets:", len(df))
print("by dataset:\n", df.groupby("dataset").size())
print()

# Replicate the bootstrap-median CI exactly as analysis_11a_ci / track code
def boot_median_ci(arr, n_boot=10000, seed=20260810):
    x = np.asarray(arr, float); x = x[np.isfinite(x)]
    if len(x) == 0: return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    b = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

EDGES = [-1,-0.2,-0.1,-0.05,-0.02,-1e-9,1e-9,0.02,0.05,0.1,0.2,1]
def hist(vals):
    h,_ = np.histogram(vals, bins=EDGES)
    labs = ["<-0.2","-0.2..-0.1","-0.1..-0.05","-0.05..-0.02","-0.02..0-","==0",
            "0+..0.02","0.02..0.05","0.05..0.1","0.1..0.2",">0.2"]
    return list(zip(labs, h.tolist()))

for ds in FLAGGED:
    sub = df[df["dataset"] == ds]
    v = sub["aia_advantage"].to_numpy()
    med, lo, hi = boot_median_ci(v)
    n_exact0 = int(np.sum(v == 0.0))
    n_memeqnon = int(np.sum(sub["bal_mem"].to_numpy() == sub["bal_non"].to_numpy()))
    print("="*86)
    print(f"DATASET: {ds}   n_cells={len(sub)}")
    print(f"  Adv_AIA: min={v.min():+.6f} q25={np.percentile(v,25):+.6f} "
          f"median={np.median(v):+.6f} q75={np.percentile(v,75):+.6f} max={v.max():+.6f}")
    print(f"  mean={v.mean():+.6f} std={v.std():+.6f}")
    print(f"  BOOTSTRAP median CI (10000, seed 20260810): median={med:+.6f} CI=[{lo:+.6f}, {hi:+.6f}]")
    print(f"  cells with aia_advantage EXACTLY 0.0 : {n_exact0}/{len(sub)}  ({100*n_exact0/len(sub):.1f}%)")
    print(f"  cells with bal_mem == bal_non exactly: {n_memeqnon}/{len(sub)}")
    print(f"  histogram of aia_advantage:")
    for lab, c in hist(v):
        print(f"      {lab:14s} {c}")
    # bal_mem / bal_non summary
    print(f"  bal_mem : min={sub['bal_mem'].min():.4f} med={sub['bal_mem'].median():.4f} max={sub['bal_mem'].max():.4f}  n_unique={sub['bal_mem'].nunique()}")
    print(f"  bal_non : min={sub['bal_non'].min():.4f} med={sub['bal_non'].median():.4f} max={sub['bal_non'].max():.4f}  n_unique={sub['bal_non'].nunique()}")
    # how many cells sit exactly at 1/k on BOTH sides (constant-prediction signature)
    k = sub["n_classes"].to_numpy()
    inv_k = 1.0 / np.where(k>0, k, np.nan)
    const_sig = np.isclose(sub["bal_mem"].to_numpy(), inv_k, atol=1e-9) & np.isclose(sub["bal_non"].to_numpy(), inv_k, atol=1e-9)
    print(f"  cells where bal_mem==bal_non==1/n_classes (constant-pred signature): {int(np.sum(const_sig))}/{len(sub)}")
    print(f"  n_classes value counts: {dict(sub['n_classes'].value_counts().sort_index())}")
    print()
