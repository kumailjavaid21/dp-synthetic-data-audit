# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2c_C_finish.py --project-root D:\myproject
"""Finish Part C aggregation from saved C_grid_cells.csv + C_permutation_null.csv."""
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
OUT=Path(_bdma_paths.path(r"D:\myproject\outputs_v3\phase2c")); OLD_FLOOR=0.0323
res=pd.read_csv(OUT/"C_grid_cells.csv"); null=pd.read_csv(OUT/"C_permutation_null.csv")
ok=res[res.status=="ok"].copy(); ok["is_degenerate"]=ok.is_degenerate.astype(bool)
clean=ok[~ok.is_degenerate].copy()
print("grid cells: %d ok, %d degenerate(constant-pred), %d non-ok rows; null draws=%d"%(
    len(ok),int(ok.is_degenerate.sum()),len(res)-len(ok),len(null)))

allnull=null.null_adv.to_numpy()
fit=null[null.perm%2==0].null_adv.to_numpy(); hold=null[null.perm%2==1].null_adv.to_numpy()
tau_rows=[]
for alpha in [0.05,0.01]:
    tg=float(np.quantile(allnull,1-alpha)); tf=float(np.quantile(fit,1-alpha)); fpr=float(np.mean(hold>tf))
    tau_rows.append({"alpha":alpha,"tau_global":tg,"tau_heldout_fit":tf,"realized_fpr":fpr,"old_floor":OLD_FLOOR})
tau_df=pd.DataFrame(tau_rows); tau_df.to_csv(OUT/"C_tau_values.csv",index=False)
TAU05=tau_df[tau_df.alpha==0.05].tau_global.iloc[0]; TAU01=tau_df[tau_df.alpha==0.01].tau_global.iloc[0]
pdt=[]
for ds,s in null.groupby("dataset"):
    pdt.append({"dataset":ds,"tau05":float(np.quantile(s.null_adv,0.95)),
                "tau01":float(np.quantile(s.null_adv,0.99)),"null_std":float(s.null_adv.std()),"n":len(s)})
pdt_df=pd.DataFrame(pdt); pdt_df.to_csv(OUT/"C_tau_per_dataset.csv",index=False)

def exf(a,t):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; return float(np.mean(x>t)) if len(x) else np.nan
rx=[]
for ds,s in clean.groupby("dataset"):
    rx.append({"scope":ds,"n":len(s),"mean_adv":float(s.qi_advantage.mean()),
               "frac>tau05":exf(s.qi_advantage,TAU05),"frac>tau01":exf(s.qi_advantage,TAU01),"frac>old":exf(s.qi_advantage,OLD_FLOOR)})
for gn,s in clean.groupby("generator"):
    rx.append({"scope":"gen:"+gn,"n":len(s),"mean_adv":float(s.qi_advantage.mean()),
               "frac>tau05":exf(s.qi_advantage,TAU05),"frac>tau01":exf(s.qi_advantage,TAU01),"frac>old":exf(s.qi_advantage,OLD_FLOOR)})
rx.append({"scope":"POOLED","n":len(clean),"mean_adv":float(clean.qi_advantage.mean()),
           "frac>tau05":exf(clean.qi_advantage,TAU05),"frac>tau01":exf(clean.qi_advantage,TAU01),"frac>old":exf(clean.qi_advantage,OLD_FLOOR)})
reexp=pd.DataFrame(rx); reexp.to_csv(OUT/"C_frac_over_tau.csv",index=False)

g=clean.groupby(["dataset","generator","sensitive_attr"]).agg(
    n=("qi_advantage","size"),mean_adv=("qi_advantage","mean")).reset_index()
g["mean>tau05"]=g.mean_adv>TAU05; g["mean>tau01"]=g.mean_adv>TAU01
g.sort_values("mean_adv",ascending=False).to_csv(OUT/"C_config_corner.csv",index=False)
# per-attr (pooled) advantage + exceedance
pa=clean.groupby(["dataset","sensitive_attr"]).agg(n=("qi_advantage","size"),mean_adv=("qi_advantage","mean"),
    frac_tau05=("qi_advantage",lambda s:exf(s,TAU05))).reset_index()
pa.to_csv(OUT/"C_per_attr.csv",index=False)

def slope_ci(x,y,nb=3000,seed=20260813):
    x=np.asarray(x,float); y=np.asarray(y,float); m=np.isfinite(x)&np.isfinite(y); x,y=x[m],y[m]
    if len(x)<5: return (np.nan,np.nan,np.nan)
    A=np.column_stack([x,np.ones_like(x)]); b=np.linalg.lstsq(A,y,rcond=None)[0][0]
    rng=np.random.default_rng(seed); bs=np.empty(nb)
    for i in range(nb):
        idx=rng.integers(0,len(x),len(x)); bs[i]=np.linalg.lstsq(np.column_stack([x[idx],np.ones(len(x))]),y[idx],rcond=None)[0][0]
    return float(b),float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))
tr_rows=[]
for ds,s in clean.groupby("dataset"):
    b,lo,hi=slope_ci(np.log(s.epsilon.to_numpy()),s.qi_advantage.to_numpy())
    tr_rows.append({"dataset":ds,"n":len(s),"slope_vs_logeps":b,"ci_lo":lo,"ci_hi":hi,"sig":(lo>0)or(hi<0)})
b,lo,hi=slope_ci(np.log(clean.epsilon.to_numpy()),clean.qi_advantage.to_numpy())
tr_rows.append({"dataset":"POOLED","n":len(clean),"slope_vs_logeps":b,"ci_lo":lo,"ci_hi":hi,"sig":(lo>0)or(hi<0)})
trend=pd.DataFrame(tr_rows); trend.to_csv(OUT/"C_eps_trend.csv",index=False)

def f(x,p=4): return f"{x:+.{p}f}" if isinstance(x,(int,float,np.floating)) and np.isfinite(x) else str(x)
print("\n"+"="*92); print("C. INDEPENDENT (permutation) tau for the Q-ATTACK vs circular floor 0.0323"); print("="*92)
for _,r in tau_df.iterrows():
    print(f"  alpha={r.alpha:.2f}: tau_independent={f(r.tau_global)}  (heldout fit {f(r.tau_heldout_fit)}, realized FPR={r.realized_fpr:.4f})  vs old {OLD_FLOOR:+.4f}")
print("\n  per-dataset null tau:")
for _,r in pdt_df.iterrows():
    print(f"    {r.dataset:20s} tau05={f(r.tau05)} tau01={f(r.tau01)} null_std={r.null_std:.4f} n={int(r.n)}")
print("\n"+"="*92); print(f"RE-EXPRESSED Q-attack advantage vs tau05={f(TAU05)} tau01={f(TAU01)}"); print("="*92)
print(f"{'scope':22s} {'n':>5s} {'mean_adv':>9s} {'frac>tau05':>10s} {'frac>tau01':>10s} {'frac>old':>9s}")
for _,r in reexp.iterrows():
    print(f"{r.scope:22s} {int(r.n):>5d} {f(r.mean_adv):>9s} {r['frac>tau05']:>10.3f} {r['frac>tau01']:>10.3f} {r['frac>old']:>9.3f}")
print("\nPER-ATTR (pooled over gen/eps/seed) Q-advantage:")
print(f"{'dataset':20s} {'attr':14s} {'n':>4s} {'mean_adv':>9s} {'frac>tau05':>10s}")
for _,r in pa.sort_values('mean_adv',ascending=False).iterrows():
    print(f"{r.dataset:20s} {r.sensitive_attr:14s} {int(r.n):>4d} {f(r.mean_adv):>9s} {r.frac_tau05:>10.3f}")
nn05=int(g['mean>tau05'].sum()); nn01=int(g['mean>tau01'].sum())
print(f"\nCONFIG corner: configs={len(g)}  mean_adv>tau05={nn05}  mean_adv>tau01={nn01}")
print(g.sort_values('mean_adv',ascending=False).head(10).to_string(index=False))
print("\n"+"="*92); print("eps-trend: slope of Q-advantage vs log(eps)"); print("="*92)
for _,r in trend.iterrows():
    print(f"  {r.dataset:20s} n={int(r.n):>4d} slope={f(r.slope_vs_logeps)} CI=[{f(r.ci_lo)},{f(r.ci_hi)}] sig={'YES' if r.sig else 'no'}")
print("\nwrote C_* to",OUT)
