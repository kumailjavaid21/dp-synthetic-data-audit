# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2d_reframe.py --project-root D:\myproject
"""Phase 2d - reframe the real-grid eps_hat_op ~0 against the detection limit."""
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import warnings; warnings.filterwarnings("ignore")
import sys
from pathlib import Path
import numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject")); OUT=REPO/"outputs_v3"/"phase2d"
d=pd.read_csv(REPO/"outputs_v2"/"mia_eps_hat_all_cells.csv")
lim=pd.read_csv(OUT/"power_detection_limit.csv").set_index("dataset")

def boot_mean_ci(a,B=5000,seed=20260814):
    a=np.asarray(a,float); a=a[np.isfinite(a)]; n=len(a)
    if n<2: return (float(a.mean()) if n else np.nan,np.nan,np.nan)
    r=np.random.default_rng(seed); bs=a[r.integers(0,n,size=(B,n))].mean(1)
    return float(a.mean()),float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))

print("="*104)
print("REFRAMED real-grid eps_hat_op_lower vs the MIA instrument's detection limit")
print("  (eps_hat_op ~0 means 'empirical eps BELOW the detection limit', NOT 'zero leakage')")
print("="*104)
rows=[]
print(f"{'dataset':20s} {'n_cells':>7s} {'mean_eps_hat':>12s} {'boot95_CI':>22s} {'max':>7s} {'det_limit_eps':>13s} {'verdict':>22s}")
for ds,s in d.groupby("dataset"):
    m,lo,hi=boot_mean_ci(s.eps_hat_op_lower.to_numpy())
    dl=float(lim.loc[ds,"det_limit_eps_pw80"]); mx=float(s.eps_hat_op_lower.max())
    under = ds in ("uci_heart_disease","uci_dropout")
    verdict=f"<det_limit {dl:.2f}" + (" (underpow)" if under else "")
    rows.append({"dataset":ds,"n":len(s),"mean":m,"ci_lo":lo,"ci_hi":hi,"max":mx,"det_limit_eps":dl})
    print(f"{ds:20s} {len(s):>7d} {m:>+12.4f} [{lo:>+.4f},{hi:>+.4f}] {mx:>+7.3f} {dl:>13.2f} {verdict:>22s}")
pd.DataFrame(rows).to_csv(OUT/"reframe_by_dataset.csv",index=False)

print("\nPer (dataset, generator): mean eps_hat_op_lower [boot95]  (all expected ~0 << det limit)")
gr=[]
for (ds,gen),s in d.groupby(["dataset","generator"]):
    m,lo,hi=boot_mean_ci(s.eps_hat_op_lower.to_numpy())
    gr.append({"dataset":ds,"generator":gen,"n":len(s),"mean":m,"ci_lo":lo,"ci_hi":hi,
               "max":float(s.eps_hat_op_lower.max()),"frac_gt0":float((s.eps_hat_op_lower>0).mean())})
grdf=pd.DataFrame(gr); grdf.to_csv(OUT/"reframe_by_dataset_generator.csv",index=False)
for ds in d.dataset.unique():
    print(f"  {ds}:")
    for _,r in grdf[grdf.dataset==ds].iterrows():
        flag="" if r.ci_hi>0.05 else " (CI within noise)"
        print(f"    {r.generator:14s} n={int(r.n):>3d} mean={r['mean']:+.4f} [{r.ci_lo:+.4f},{r.ci_hi:+.4f}] max={r['max']:+.3f} frac>0={r.frac_gt0:.2f}{flag}")
print("\nwrote reframe_by_dataset.csv, reframe_by_dataset_generator.csv to",OUT)
