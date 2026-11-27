# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase3_item4.py --project-root D:\myproject
"""Phase 3a item 4 (R2#10): P3 collider-free apply-or-drop on fidelity-vs-leakage.

Relationship under test: does higher fidelity (lower marginal TV error) co-occur
with higher membership/attribute leakage (Adv_AIA)?  A naive pooled regression can
be confounded (eps is a common cause of both; dataset difficulty differs) or
collider-biased, and Adv_AIA floors at 0 (degenerate/no-signal cells pile up).

P3 machinery applied:
  (a) a priori stratification  -> dataset fixed effects + log(eps) covariate
      (pre-specified strata, NOT data-driven conditioning on a collider)
  (b) Tobit (left-censored-at-0) regression for the Adv_AIA floor.

Reported WITH and WITHOUT the correction; if the fidelity->leakage coefficient is
non-significant either way, the conclusion is unchanged (shown explicitly).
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
from scipy import stats, optimize
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject")); OUT=REPO/"outputs_v3"/"phase3"; OUT.mkdir(parents=True,exist_ok=True)
P2=REPO/"outputs_v3"/"phase2"

panel=pd.read_csv(P2/"A_full_measured_panel.csv")
util=pd.read_csv(P2/"B_utility_cells.csv"); util=util[util.status=="ok"]
# cell-level Adv_AIA = mean over NON-degenerate attributes
aia=panel[~panel.is_degenerate].groupby(["dataset","generator","epsilon","seed"]).aia_advantage.mean().reset_index()
df=aia.merge(util[["dataset","generator","epsilon","seed","marginal_err","tstr_auc"]],
             on=["dataset","generator","epsilon","seed"],how="inner").dropna(subset=["marginal_err","aia_advantage"])
df["log_eps"]=np.log(df.epsilon)
df.to_csv(OUT/"item4_cells.csv",index=False)
print(f"cells merged: {len(df)}  (datasets={df.dataset.nunique()}, gens={df.generator.nunique()})")
print(f"marginal_err range [{df.marginal_err.min():.3f},{df.marginal_err.max():.3f}]  Adv_AIA range [{df.aia_advantage.min():.3f},{df.aia_advantage.max():.3f}]")

y=df.aia_advantage.to_numpy()
me=df.marginal_err.to_numpy()
mez=(me-me.mean())/me.std()  # standardized fidelity-error

def ols(X,y):
    b,res,rk,sv=np.linalg.lstsq(X,y,rcond=None)
    yhat=X@b; n,k=X.shape; dof=n-k
    sig2=((y-yhat)**2).sum()/dof
    cov=sig2*np.linalg.pinv(X.T@X); se=np.sqrt(np.diag(cov))
    t=b/se; p=2*stats.t.sf(np.abs(t),dof)
    return b,se,t,p

# ---------- WITHOUT correction: pooled OLS + Pearson ----------
r,rp=stats.pearsonr(me,y)
X0=np.column_stack([np.ones_like(mez),mez])
b0,se0,t0,p0=ols(X0,y)
print("\n"+"="*96); print("WITHOUT P3 correction (naive pooled)"); print("="*96)
print(f"  Pearson r(marginal_err, Adv_AIA) = {r:+.4f}  p={rp:.3g}")
print(f"  OLS Adv_AIA ~ marginal_err(std): slope={b0[1]:+.5f} SE={se0[1]:.5f} t={t0[1]:+.2f} p={p0[1]:.3g}")
print(f"    (negative slope would mean 'better fidelity -> more leakage'; sign here: {'neg' if b0[1]<0 else 'pos'})")

# ---------- WITH P3 (a): a priori stratification = dataset FE + log eps ----------
ds_d=pd.get_dummies(df.dataset,prefix="ds",drop_first=True).to_numpy(float)
lez=(df.log_eps.to_numpy()-df.log_eps.mean())/df.log_eps.std()
Xs=np.column_stack([np.ones_like(mez),mez,lez,ds_d])
bs,ses,ts,ps=ols(Xs,y)
print("\n"+"="*96); print("WITH P3 (a) a priori stratification: dataset fixed effects + log(eps) covariate"); print("="*96)
print(f"  OLS Adv_AIA ~ marginal_err(std) + log_eps(std) + C(dataset):")
print(f"    marginal_err slope={bs[1]:+.5f} SE={ses[1]:.5f} t={ts[1]:+.2f} p={ps[1]:.3g}")
print(f"    log_eps      slope={bs[2]:+.5f} SE={ses[2]:.5f} t={ts[2]:+.2f} p={ps[2]:.3g}")

# ---------- WITH P3 (b): Tobit left-censored at 0 (floor handling) ----------
L=0.0
yc=np.maximum(y,L); cens=(y<=L)  # operational leakage floors at 0; <=0 treated as censored
Xt=Xs
def tobit_negll(params):
    beta=params[:-1]; logs=params[-1]; s=np.exp(logs); xb=Xt@beta
    ll=np.empty(len(yc))
    un=~cens; z=(yc[un]-xb[un])/s
    ll[un]=stats.norm.logpdf(z)-logs
    cz=(L-xb[cens])/s
    ll[cens]=stats.norm.logcdf(cz)
    return -ll.sum()
p_init=np.concatenate([bs,[np.log(max(y.std(),1e-3))]])
res=optimize.minimize(tobit_negll,p_init,method="Nelder-Mead",
                      options={"maxiter":50000,"maxfev":50000,"xatol":1e-9,"fatol":1e-11})
res=optimize.minimize(tobit_negll,res.x,method="Nelder-Mead",
                      options={"maxiter":50000,"maxfev":50000,"xatol":1e-10,"fatol":1e-12})
bt=res.x[:-1]; st=np.exp(res.x[-1])
# SE via finite-difference Hessian of the negative log-likelihood
def _hess(f,x,eps=1e-4):
    n=len(x); H=np.zeros((n,n)); fx=f(x)
    for i in range(n):
        for j in range(i,n):
            xi=x.copy(); xi[i]+=eps; xi[j]+=eps; fpp=f(xi)
            xi=x.copy(); xi[i]+=eps; xi[j]-=eps; fpm=f(xi)
            xi=x.copy(); xi[i]-=eps; xi[j]+=eps; fmp=f(xi)
            xi=x.copy(); xi[i]-=eps; xi[j]-=eps; fmm=f(xi)
            H[i,j]=H[j,i]=(fpp-fpm-fmp+fmm)/(4*eps*eps)
    return H
try:
    H=_hess(tobit_negll,res.x); cov=np.linalg.pinv(H); se_t=np.sqrt(np.clip(np.diag(cov),0,None))[:-1]
except Exception:
    se_t=np.full(len(bt),np.nan)
tt=bt/se_t; pt=2*stats.norm.sf(np.abs(tt))
print("\n"+"="*96); print("WITH P3 (b) Tobit (left-censored at 0) + dataset FE + log(eps)  [FULL P3]"); print("="*96)
print(f"  n_censored(Adv<=0) = {int(cens.sum())}/{len(yc)}  sigma={st:.4f}  converged={res.success}")
print(f"    marginal_err slope={bt[1]:+.5f} SE={se_t[1]:.5f} z={tt[1]:+.2f} p={pt[1]:.3g}")
print(f"    log_eps      slope={bt[2]:+.5f} SE={se_t[2]:.5f} z={tt[2]:+.2f} p={pt[2]:.3g}")

# ---------- comparison table ----------
comp=pd.DataFrame([
 {"model":"WITHOUT (pooled OLS)","me_slope":b0[1],"me_SE":se0[1],"me_p":p0[1],"sig@.05":p0[1]<0.05},
 {"model":"P3a stratified OLS (ds FE + log eps)","me_slope":bs[1],"me_SE":ses[1],"me_p":ps[1],"sig@.05":ps[1]<0.05},
 {"model":"P3 full Tobit (censored@0 + ds FE + log eps)","me_slope":bt[1],"me_SE":se_t[1],"me_p":pt[1],"sig@.05":pt[1]<0.05},
])
comp.to_csv(OUT/"item4_p3_comparison.csv",index=False)
print("\n"+"="*96); print("COMPARISON: marginal_err -> Adv_AIA coefficient (standardized)"); print("="*96)
print(comp.to_string(index=False))
anysig=comp["sig@.05"].any()
print(f"\n  any model finds a significant fidelity->leakage coefficient? {anysig}")
print("  VERDICT: " + ("P3 CHANGES the conclusion (a coefficient flips significance)." if anysig
      else "P3 does NOT change the conclusion: the fidelity->leakage coefficient is non-significant "
           "WITH and WITHOUT the collider-free correction (no detectable fidelity-leakage tradeoff)."))
# also show per-dataset within-stratum Pearson to demonstrate no hidden within-stratum signal
print("\n  within-dataset Pearson r(marginal_err, Adv_AIA) (a priori strata):")
for ds,s in df.groupby("dataset"):
    if len(s)>3:
        rr,pp=stats.pearsonr(s.marginal_err,s.aia_advantage)
        print(f"    {ds:20s} n={len(s):>3d} r={rr:+.3f} p={pp:.3g}")
print("\nwrote item4_cells.csv, item4_p3_comparison.csv to",OUT)
