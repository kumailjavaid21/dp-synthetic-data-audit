# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2_corner.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
OUT=Path(_bdma_paths.path(r"D:\myproject\outputs_v3\phase2")); NOISE=0.0323
panel=pd.read_csv(OUT/"A_full_measured_panel.csv")
U=pd.read_csv(OUT/"B_utility_cells.csv"); U=U[U.status=="ok"]
cell=panel[~panel.is_degenerate].merge(
    U[["dataset","generator","epsilon","seed","tstr_auc","marginal_err","query_acc"]],
    on=["dataset","generator","epsilon","seed"],how="left")
cell["abs_adv"]=cell.aia_advantage.abs()

print("=== Single-cell 'corner' (adv>floor & tstr_auc>0.6 & adv>0): breakdown by dataset ===")
corner=cell[(cell.aia_advantage>NOISE)&(cell.tstr_auc>0.6)]
print("total:",len(corner),"of",len(cell),"non-degenerate attr-cells")
print(corner.dataset.value_counts().to_string())

print("\n=== CONFIG-LEVEL corner: per (dataset,generator,sensitive_attr) over 5 seeds x eps ===")
print("    (mean adv over non-degenerate cells vs per-cell floor; utility = median over the config)")
g=cell.groupby(["dataset","generator","sensitive_attr"]).agg(
    n=("aia_advantage","size"),
    mean_adv=("aia_advantage","mean"),
    med_tstr=("tstr_auc","median"),
    med_marg=("marginal_err","median")).reset_index()
g["mean_adv_gt_floor"]=g.mean_adv>NOISE
nconf=len(g); nfloor=int(g.mean_adv_gt_floor.sum())
print(f"configs total={nconf}  with mean_adv>floor={nfloor}")
cfloor=g[g.mean_adv_gt_floor].sort_values("mean_adv",ascending=False)
if len(cfloor):
    print(cfloor.to_string(index=False))
else:
    print("  NONE: no (dataset,generator,attr) config has mean Adv_AIA above the noise floor.")

print("\n=== per-eps x config strongest positives (top configs by mean_adv) regardless of floor ===")
print(g.sort_values("mean_adv",ascending=False).head(8).to_string(index=False))

# utility sanity: TSTR AUC for identity-ish high eps vs low, and degen vs normal already shown
print("\n=== informative-release check: among NON-degenerate cells, utility distribution ===")
nd=cell
print(f"  non-degenerate cells: median tstr_auc={nd.tstr_auc.median():.3f}  "
      f"frac tstr_auc>0.6={np.mean(nd.tstr_auc>0.6):.2f}  median marg_err={nd.marginal_err.median():.3f}")
print(f"  of the pooled AIA signal datasets:")
for ds in ["acs_pums","uci_dropout"]:
    s=nd[nd.dataset==ds]
    print(f"    {ds}: median tstr_auc={s.tstr_auc.median():.3f} (range {s.tstr_auc.min():.2f}-{s.tstr_auc.max():.2f}), median marg_err={s.marginal_err.median():.3f}")
