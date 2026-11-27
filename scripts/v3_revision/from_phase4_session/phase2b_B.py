# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2b_B.py --project-root D:\myproject
"""Phase 2b - Part B: eps-slope positive control + power.

Reuses the Track-C spike construction (exact-duplicate verbatim memorization):
replace a fraction f of base DP synth rows with verbatim member rows, under the
SAME AIA harness. Two schedules:
  - increasing f(eps): leakage grows with eps  -> expect POSITIVE slope
  - fixed f across eps: leakage constant       -> expect FLAT slope (sanity)
Plus a scaling sweep of the increasing schedule to find the smallest spike at
which the slope is significant, and the minimum detectable slope (power) given
5 eps x 5 seeds using the real-data residual noise. Cached synth only.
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
from sklearn.metrics import balanced_accuracy_score
from scipy.stats import norm

REPO=Path(_bdma_paths.path(r"D:\myproject"));
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v3"/"phase2b"; OUT.mkdir(parents=True,exist_ok=True)
GRID=REPO/"outputs_v2"/"grid"
BASE_GEN="dp_aim"; EPS=[0.5,1.0,2.0,3.0,5.0]; SEEDS=[11,22,33,44,55]; CAP=5000
CONTROL=[("uci_adult","sex"),("acs_pums","DIS"),("uci_bank_marketing","education")]

def _resolve_attr(df,spec):
    if spec in df.columns:
        u=sorted(set(df[spec].astype(str).tolist()))
        return np.asarray(pd.Categorical(df[spec].astype(str),categories=u).codes),[spec]
    ohe=[c for c in df.columns if str(c).startswith(spec+"_")]
    if not ohe: return None
    return df[ohe].astype(np.float32).to_numpy().argmax(1).astype(np.int64),ohe
def _nn(X_syn,y_syn,Xq,batch=500):
    nq=Xq.shape[0]; out=np.empty(nq,dtype=y_syn.dtype); ss=(X_syn*X_syn).sum(1)
    for i in range(0,nq,batch):
        j=min(i+batch,nq); q=Xq[i:j]
        d=(q*q).sum(1,keepdims=True)+ss[None,:]-2*(q@X_syn.T); out[i:j]=y_syn[np.argmin(d,1)]
    return out
_cache={}
def splits(ds,seed):
    if ds not in _cache:
        d=get_dataset(ds); _cache[ds]=(d.load_train(),d.load_test())
    tr,te=_cache[ds]; n=min(CAP,len(tr),len(te))
    return (tr.sample(n=n,random_state=seed).reset_index(drop=True),
            te.sample(n=n,random_state=seed).reset_index(drop=True))

def spiked_adv(ds,spec,eps,seed,frac):
    """exact-duplicate spike at fraction frac on base DP synth at this eps."""
    sp=GRID/ds/BASE_GEN/f"eps{eps}"/f"seed{seed}"/"synth.csv"
    if not sp.exists(): return None
    synth=pd.read_csv(sp); tr,te=splits(ds,seed)
    lm=_resolve_attr(tr,spec); ln=_resolve_attr(te,spec); ls=_resolve_attr(synth,spec)
    if lm is None or ln is None or ls is None: return None
    y_mem,drop=lm; y_non,_=ln; y_syn_full,_=ls
    feat=[c for c in tr.columns if c in te.columns and c in synth.columns and c not in drop
          and str(c).lower() not in {"target","target_bin","label","y"}]
    X_mem=tr[feat].astype(np.float32).to_numpy(); X_non=te[feat].astype(np.float32).to_numpy()
    X_syn_full=synth[feat].astype(np.float32).to_numpy()
    if (~np.isfinite(X_syn_full)).any(): return None
    N=min(CAP,X_mem.shape[0]); n_leak=int(round(frac*N)); n_base=N-n_leak
    rng=np.random.default_rng(seed*100003+hash("exact-duplicate")%997)
    if X_syn_full.shape[0]>=n_base:
        bidx=rng.choice(X_syn_full.shape[0],size=n_base,replace=False)
    else:
        bidx=rng.choice(X_syn_full.shape[0],size=n_base,replace=True)
    X_fill=X_syn_full[bidx]; y_fill=y_syn_full[bidx]
    X_leak=X_mem[:n_leak].copy(); y_leak=y_mem[:n_leak].copy()
    X_syn=np.vstack([X_leak,X_fill]) if n_leak>0 else X_fill
    y_syn=np.concatenate([y_leak,y_fill]) if n_leak>0 else y_fill
    if len(np.unique(y_syn))<2: return None
    bm=float(balanced_accuracy_score(y_mem,_nn(X_syn,y_syn,X_mem)))
    bn=float(balanced_accuracy_score(y_non,_nn(X_syn,y_syn,X_non)))
    return bm-bn

def slope_ci(x,y,nb=2000,seed=20260810):
    x=np.asarray(x,float); y=np.asarray(y,float)
    A=np.column_stack([x,np.ones_like(x)]); b=np.linalg.lstsq(A,y,rcond=None)[0][0]
    rng=np.random.default_rng(seed); bs=np.empty(nb)
    for i in range(nb):
        idx=rng.integers(0,len(x),len(x)); Ai=np.column_stack([x[idx],np.ones(len(x))])
        bs[i]=np.linalg.lstsq(Ai,y[idx],rcond=None)[0][0]
    return float(b),float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))

# schedules
INCR={0.5:0.00,1.0:0.02,2.0:0.05,3.0:0.10,5.0:0.20}   # leakage grows with eps
FIXED={e:0.10 for e in EPS}                             # constant leakage
SCALES=[0.05,0.10,0.20,0.35,0.50,0.75,1.00]            # scale the INCR schedule

rows=[]
for ds,spec in CONTROL:
    for sched_name,sched in [("increasing",INCR),("fixed",FIXED)]:
        for seed in SEEDS:
            for e in EPS:
                adv=spiked_adv(ds,spec,e,seed,sched[e])
                if adv is None: continue
                rows.append({"dataset":ds,"sensitive_attr":spec,"schedule":sched_name,
                             "eps":e,"seed":seed,"frac":sched[e],"adv":adv})
    # scaling sweep (increasing shape x scale)
    for s in SCALES:
        for seed in SEEDS:
            for e in EPS:
                adv=spiked_adv(ds,spec,e,seed,INCR[e]*s)
                if adv is None: continue
                rows.append({"dataset":ds,"sensitive_attr":spec,"schedule":f"scale_{s}",
                             "eps":e,"seed":seed,"frac":INCR[e]*s,"adv":adv})
    print("  done control",ds,spec,flush=True)
D=pd.DataFrame(rows); D.to_csv(OUT/"B_spike_control_cells.csv",index=False)

# ---- slope recovery for named schedules ----
print("\n"+"="*92); print("B. POSITIVE-CONTROL SLOPE RECOVERY (Adv vs log eps)"); print("="*92)
sl_rows=[]
for ds,spec in CONTROL:
    for sched in ["increasing","fixed"]:
        s=D[(D.dataset==ds)&(D.sensitive_attr==spec)&(D.schedule==sched)]
        if len(s)<10: continue
        b,lo,hi=slope_ci(np.log(s.eps.to_numpy()),s.adv.to_numpy())
        sig = (lo>0) or (hi<0)
        sl_rows.append({"dataset":ds,"attr":spec,"schedule":sched,"n":len(s),
                        "slope":b,"ci_lo":lo,"ci_hi":hi,"significant":sig})
sl=pd.DataFrame(sl_rows); sl.to_csv(OUT/"B_slope_recovery.csv",index=False)
for _,r in sl.iterrows():
    print(f"  {r.dataset:20s} {r.attr:14s} {r.schedule:10s} slope={r.slope:+.5f} "
          f"CI=[{r.ci_lo:+.5f},{r.ci_hi:+.5f}]  significant={'YES' if r.significant else 'no'}")

# ---- scaling sweep: smallest spike with significant positive slope ----
print("\n"+"="*92); print("SCALING SWEEP: smallest spike at which slope becomes significant (>0)"); print("="*92)
sw_rows=[]
for ds,spec in CONTROL:
    first=None
    for s in SCALES:
        sub=D[(D.dataset==ds)&(D.sensitive_attr==spec)&(D.schedule==f"scale_{s}")]
        if len(sub)<10: continue
        b,lo,hi=slope_ci(np.log(sub.eps.to_numpy()),sub.adv.to_numpy())
        sig=lo>0
        maxfrac=INCR[5.0]*s
        sw_rows.append({"dataset":ds,"attr":spec,"scale":s,"max_frac":maxfrac,
                        "slope":b,"ci_lo":lo,"ci_hi":hi,"sig_pos":sig})
        if sig and first is None: first=(s,maxfrac,b,lo,hi)
    if first:
        print(f"  {ds:20s} {spec:14s}: first significant at scale={first[0]} (max spike frac={first[1]:.3f}) "
              f"slope={first[2]:+.5f} CI=[{first[3]:+.5f},{first[4]:+.5f}]")
    else:
        print(f"  {ds:20s} {spec:14s}: never significant in sweep")
pd.DataFrame(sw_rows).to_csv(OUT/"B_scaling_sweep.csv",index=False)

# ---- minimum detectable slope (power) from REAL-data residual noise ----
print("\n"+"="*92); print("MINIMUM DETECTABLE SLOPE (power), 5 eps x 5 seeds design"); print("="*92)
panel=pd.read_csv(REPO/"outputs_v3"/"phase2"/"A_full_measured_panel.csv")
real=panel[~panel.is_degenerate]
x_design=np.repeat(np.log(np.array(EPS)),5); Sxx=float(np.sum((x_design-x_design.mean())**2))
# residual sigma per dataset: std of adv within (gen,attr,eps) groups (seed noise)
print(f"  design Sxx (log-eps, 25 pts) = {Sxx:.4f}")
print(f"  {'dataset':20s} {'resid_sigma':>11s} {'SE_slope':>9s} {'MDS(a=.05,pw=.8,1-sided)':>26s} {'obs_real_slope':>15s}")
mds_rows=[]
for ds in ["acs_pums","uci_adult","uci_bank_marketing","oulad","uci_dropout","uci_heart_disease"]:
    s=real[real.dataset==ds]
    resid=s.groupby(["generator","sensitive_attr","epsilon"]).aia_advantage.transform(lambda z: z-z.mean())
    sigma=float(np.nanstd(resid))
    se=sigma/np.sqrt(Sxx); mds=(norm.ppf(0.95)+norm.ppf(0.8))*se
    # observed real slope (pooled over gen/attr for this dataset)
    ss=s.dropna(subset=["aia_advantage","epsilon"])
    bx=np.log(ss.epsilon.to_numpy()); by=ss.aia_advantage.to_numpy()
    obs=np.linalg.lstsq(np.column_stack([bx,np.ones_like(bx)]),by,rcond=None)[0][0] if len(ss)>5 else np.nan
    mds_rows.append({"dataset":ds,"resid_sigma":sigma,"se_slope":se,"mds_80":mds,"obs_real_slope":obs})
    print(f"  {ds:20s} {sigma:>11.4f} {se:>9.5f} {mds:>26.5f} {obs:>+15.5f}")
pd.DataFrame(mds_rows).to_csv(OUT/"B_min_detectable_slope.csv",index=False)
print("\nwrote B_* to",OUT)
