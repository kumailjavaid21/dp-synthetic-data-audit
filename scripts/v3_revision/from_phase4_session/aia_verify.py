# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/aia_verify.py --project-root D:\myproject
"""READ-ONLY verification of the exact-zero mechanism."""
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import numpy as np, pandas as pd
BASE = _bdma_paths.path(r"D:\myproject\outputs_v2\exhibits_8b")
FLAGGED = ["uci_bank_marketing","acs_pums","uci_dropout","uci_heart_disease"]
e = pd.read_csv(BASE+r"\10E_dp_grid_aia.csv").rename(columns={"n_classes_synth":"n_classes"})
a = pd.read_csv(BASE+r"\11TA_dp_grid_aia.csv")
cols=["dataset","generator","epsilon","seed","sensitive_attr","bal_mem","bal_non","aia_advantage","n_classes","n_mem"]
df=pd.concat([e.assign(n_mem=e.get("n_mem"))[cols], a[cols]],ignore_index=True)
df=df[df.dataset.isin(FLAGGED)].copy()

def boot_median_ci(arr,n_boot=10000,seed=20260810):
    x=np.asarray(arr,float); x=x[np.isfinite(x)]
    if len(x)==0: return (np.nan,)*3
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(x),size=(n_boot,len(x)))
    b=np.median(x[idx],axis=1); return float(np.median(x)),float(np.percentile(b,2.5)),float(np.percentile(b,97.5))

print(">>> (1) classes-per-row ratio for the high-card trap attributes")
for (ds,sa),s in df.groupby(["dataset","sensitive_attr"]):
    r = (s.n_classes/s.n_mem).median()
    if s.n_classes.median()>=1000:
        print(f"   {ds:20s} {sa:12s}  med n_classes={s.n_classes.median():.0f}  med n_mem={s.n_mem.median():.0f}  classes/row={r:.3f}")

print("\n>>> (2) bootstrap-median zero-width is a TIE artifact (synthetic demo)")
rng=np.random.default_rng(0)
for frac0 in [0.1,0.25,0.4]:
    n=280; k=int(n*frac0)
    arr=np.concatenate([np.zeros(k), rng.normal(0,0.01,n-k)])  # spread + point mass at 0
    m,lo,hi=boot_median_ci(arr)
    print(f"   frac_exact0={frac0:.2f}  spread std=0.01  -> median={m:+.5f} CI=[{lo:+.5f},{hi:+.5f}]  width={hi-lo:.5f}")

print("\n>>> (3) per-dataset CI: ALL cells  vs  EXCLUDING high-card trap attrs (n_classes>=1000)")
for ds in FLAGGED:
    s=df[df.dataset==ds]
    m,lo,hi=boot_median_ci(s.aia_advantage.to_numpy())
    s2=s[s.n_classes<1000]
    m2,lo2,hi2=boot_median_ci(s2.aia_advantage.to_numpy())
    print(f"   {ds:20s}  ALL (n={len(s):3d}): med={m:+.4f} CI=[{lo:+.4f},{hi:+.4f}]   "
          f"| no-trap (n={len(s2):3d}): med={m2:+.4f} CI=[{lo2:+.4f},{hi2:+.4f}]")

print("\n>>> (4) mean-based CI (not median) on ALL cells, per dataset")
def boot_mean_ci(arr,n_boot=10000,seed=20260810):
    x=np.asarray(arr,float); x=x[np.isfinite(x)]
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(x),size=(n_boot,len(x)))
    b=np.mean(x[idx],axis=1); return float(np.mean(x)),float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
for ds in FLAGGED:
    s=df[df.dataset==ds]; m,lo,hi=boot_mean_ci(s.aia_advantage.to_numpy())
    print(f"   {ds:20s}  mean={m:+.5f} CI=[{lo:+.5f},{hi:+.5f}]")
