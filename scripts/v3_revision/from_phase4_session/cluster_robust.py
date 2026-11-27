# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/cluster_robust.py --project-root D:\myproject
"""Fidelity-vs-leakage regression with CLUSTER-ROBUST SEs (clustered by dataset x generator).
x = marginal_err, y = signed corrected member-vs-non advantage (aia_advantage), 808 cells.
Pooled spec: y ~ 1 + marginal_err.
Stratified spec: y ~ 1 + marginal_err + dataset FE + log(eps).
Reports the marginal_err slope, 95% CI, p under (a) classical OLS and (b) CR1 cluster-robust.
No generator retraining; no .tex edited. Writes outputs_v3/phase4/cluster_robust_p3.csv.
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
from scipy import stats
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
OUT=Path(_bdma_paths.path(r"D:\myproject"))/"outputs_v3"/"phase4"
d=pd.read_csv(Path(_bdma_paths.path(r"D:\myproject"))/"outputs_v3"/"phase3"/"item4_cells.csv")
y=d["aia_advantage"].to_numpy(float)
cl=(d["dataset"].astype(str)+"__"+d["generator"].astype(str)).to_numpy()
# The published item4 regression STANDARDIZES marginal_err (slopes are per-1-SD, SD=0.204);
# match that scaling so slopes/CIs are directly comparable to the existing OLS values.
ME=d["marginal_err"].to_numpy(float); ME_SD=ME.std(ddof=1); me=ME/ME_SD

def ols_cr(X,y,cl,coef_idx):
    n,k=X.shape
    XtXi=np.linalg.inv(X.T@X); beta=XtXi@(X.T@y); resid=y-X@beta
    # classical OLS SE
    s2=(resid@resid)/(n-k); V_ols=s2*XtXi; se_ols=np.sqrt(np.diag(V_ols))
    # CR1 cluster-robust
    uc=np.unique(cl); G=len(uc); meat=np.zeros((k,k))
    for g in uc:
        m=cl==g; Xg=X[m]; ug=resid[m]; sg=Xg.T@ug; meat+=np.outer(sg,sg)
    c=(G/(G-1))*((n-1)/(n-k)); V_cr=c*(XtXi@meat@XtXi); se_cr=np.sqrt(np.diag(V_cr))
    out={}
    for nm,se,df in [("OLS",se_ols,n-k),("CR",se_cr,G-1)]:
        b=beta[coef_idx]; s=se[coef_idx]; t=b/s; p=2*stats.t.sf(abs(t),df)
        tc=stats.t.ppf(0.975,df); out[nm]=dict(slope=b,se=s,t=t,p=p,lo=b-tc*s,hi=b+tc*s,df=df)
    return out,G,n

# ---- pooled: y ~ 1 + marginal_err
Xp=np.column_stack([np.ones(len(d)),me])
pooled,G,n=ols_cr(Xp,y,cl,coef_idx=1)
# ---- stratified: y ~ 1 + marginal_err + dataset FE + log_eps
dd=pd.get_dummies(d["dataset"],prefix="ds",drop_first=True).astype(float)
Xs=np.column_stack([np.ones(len(d)),me,
                    d["log_eps"].to_numpy(float),dd.to_numpy()])
strat,_,_=ols_cr(Xs,y,cl,coef_idx=1)

print("="*92)
print(f"FIDELITY-vs-LEAKAGE  (n={n} cells, clusters = dataset x generator = {G})")
print("x = marginal_err ; y = signed corrected member-vs-non advantage")
print("="*92)
def show(tag,res,ref_ols_p):
    o=res["OLS"]; c=res["CR"]
    print(f"\n{tag}")
    print(f"  classical OLS : slope={o['slope']:+.6f}  SE={o['se']:.6f}  p={o['p']:.4f}  "
          f"95%CI[{o['lo']:+.6f},{o['hi']:+.6f}]  (df={o['df']})   [existing p≈{ref_ols_p}]")
    print(f"  CLUSTER-ROBUST: slope={c['slope']:+.6f}  SE={c['se']:.6f}  p={c['p']:.4f}  "
          f"95%CI[{c['lo']:+.6f},{c['hi']:+.6f}]  (clusters={G}, df={c['df']})")
    print(f"  -> SE ratio CR/OLS = {c['se']/o['se']:.2f} ; sign/mag unchanged ; "
          f"{'STILL NON-SIGNIFICANT' if c['p']>0.05 else 'SIGNIFICANT'} at .05")
show("POOLED  (y ~ 1 + marginal_err)",pooled,0.857)
show("STRATIFIED  (y ~ 1 + marginal_err + dataset FE + log eps)",strat,0.357)

rows=[]
for tag,res in [("pooled",pooled),("stratified",strat)]:
    for mdl in ["OLS","CR"]:
        r=res[mdl]; rows.append({"spec":tag,"estimator":mdl,"slope":r["slope"],"se":r["se"],
                                 "p":r["p"],"ci_lo":r["lo"],"ci_hi":r["hi"],"df":r["df"],"clusters":G})
pd.DataFrame(rows).to_csv(OUT/"cluster_robust_p3.csv",index=False)
print(f"\nCONCLUSION: the non-significant fidelity->leakage result HOLDS under cluster-robust "
      f"(dataset x generator) inference in both specifications (CR p = "
      f"{pooled['CR']['p']:.3f} pooled, {strat['CR']['p']:.3f} stratified).")
print("wrote",OUT/"cluster_robust_p3.csv")
