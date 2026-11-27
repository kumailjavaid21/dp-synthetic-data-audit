# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/taskB_cluster_bootstrap.py --project-root D:\myproject
"""(B) Release-level & (dataset x generator) cluster bootstrap of the pooled grid-mean
advantage, for BOTH instruments, next to the current cell-level BCa.

Instrument 1 (memorization 1-NN): outputs_v3/phase2/A_full_measured_panel.csv, aia_advantage,
  non-degenerate (1799 cells). Published cell-level BCa POOLED_ALL = [0.000134, 0.003218].
Instrument 2 (attribute-only CM): outputs_v3/phase2c/C_grid_cells.csv, qi_advantage,
  status==ok & not degenerate (986 cells).

Units:
  cell    = (dataset, generator, epsilon, seed, sensitive_attr)   [current BCa resamples these]
  release = (dataset, generator, epsilon, seed)                   [bundles a release's attrs]
  dxg     = (dataset, generator)

Cluster bootstrap: resample clusters with replacement, pool their cells, take the grid mean;
10000 reps; 95% percentile interval. No retraining, no .tex edits.
"""
from __future__ import annotations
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
from scipy.stats import norm
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject")); OUT=REPO/"outputs_v3"/"phase4"
NB=10000; SEED=20260824

def bca(x,nb=10000,s=SEED):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; n=len(x)
    th=float(x.mean())
    b=x[np.random.default_rng(s).integers(0,n,size=(nb,n))].mean(1)
    p=min(max(np.mean(b<th),1/(nb+1)),1-1/(nb+1)); z0=norm.ppf(p)
    jk=(x.sum()-x)/(n-1); jb=jk.mean(); den=6*(np.sum((jb-jk)**2)**1.5); ac=(np.sum((jb-jk)**3)/den) if den else 0.0
    f=lambda z: norm.cdf(z0+(z0+z)/(1-ac*(z0+z)))
    lo=float(np.percentile(b,100*f(norm.ppf(.025)))); hi=float(np.percentile(b,100*f(norm.ppf(.975))))
    return th,lo,hi

def cluster_boot(df,advcol,keys,nb=NB,s=SEED):
    """Resample whole clusters (defined by `keys`) with replacement; statistic = grid mean
    of all cells in the resampled clusters."""
    rng=np.random.default_rng(s)
    groups=[g[advcol].to_numpy(float) for _,g in df.groupby(keys,sort=False)]
    groups=[g[np.isfinite(g)] for g in groups]; groups=[g for g in groups if len(g)]
    G=len(groups); sums=np.array([g.sum() for g in groups]); cnts=np.array([len(g) for g in groups])
    means=np.empty(nb)
    for b in range(nb):
        idx=rng.integers(0,G,size=G)
        means[b]=sums[idx].sum()/cnts[idx].sum()
    th=float(np.concatenate(groups).mean())
    return th,float(np.percentile(means,2.5)),float(np.percentile(means,97.5)),G

def run(df,advcol,name,pub=None):
    df=df.copy()
    print("="*96); print(f"INSTRUMENT: {name}   cells={len(df)}  (advantage column: {advcol})"); print("="*96)
    th,lo,hi=bca(df[advcol].to_numpy(float))
    print(f"  cell-level BCa (current):              mean={th:+.6f}  95% CI [{lo:+.6f}, {hi:+.6f}]  (ncells={len(df)})")
    if pub: print(f"    published POOLED_ALL BCa:            mean={pub[0]:+.6f}  95% CI [{pub[1]:+.6f}, {pub[2]:+.6f}]")
    rt,rlo,rhi,rg=cluster_boot(df,advcol,["dataset","generator","epsilon","seed"])
    print(f"  release cluster bootstrap:             mean={rt:+.6f}  95% CI [{rlo:+.6f}, {rhi:+.6f}]  (nreleases={rg})")
    dt,dlo,dhi,dg=cluster_boot(df,advcol,["dataset","generator"])
    print(f"  (dataset x generator) cluster bootstrap: mean={dt:+.6f}  95% CI [{dlo:+.6f}, {dhi:+.6f}]  (nclusters={dg})")
    return [
      {"instrument":name,"method":"cell_BCa","mean":th,"lo":lo,"hi":hi,"n_units":len(df)},
      {"instrument":name,"method":"release_cluster_boot","mean":rt,"lo":rlo,"hi":rhi,"n_units":rg},
      {"instrument":name,"method":"dataset_x_generator_cluster_boot","mean":dt,"lo":dlo,"hi":dhi,"n_units":dg},
    ]

mem=pd.read_csv(OUT.parent/"phase2"/"A_full_measured_panel.csv")
mem=mem[~mem.is_degenerate.astype(bool)]
attr=pd.read_csv(OUT.parent/"phase2c"/"C_grid_cells.csv")
attr=attr[(attr.status=="ok")&(~attr.is_degenerate.astype(bool))]

rows=[]
rows+=run(mem,"aia_advantage","memorization_1nn",pub=(0.001688,0.000134,0.003218))
rows+=run(attr,"qi_advantage","attribute_only_cm")
pd.DataFrame(rows).to_csv(OUT/"taskB_cluster_bootstrap.csv",index=False)
print("\nwrote taskB_cluster_bootstrap.csv")
