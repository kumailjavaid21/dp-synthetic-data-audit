# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/taskC_leave_generator_out.py --project-root D:\myproject
"""(C) Leave-generator-out robustness for BOTH instruments.

All 55 primary-grid exclusions are PrivBayes / PATE-GAN, so the completed subset
over-represents the other four generators. Recompute, per instrument, on the FULL cohort
and with (i) PrivBayes dropped, (ii) PATE-GAN dropped, (iii) both dropped:
  - pooled advantage (+ cell-level BCa)
  - membership-permutation thresholds tau.05 / tau.01 (stratified within S, re-pooled over
    the retained cells only)
  - exceedance counts: # of (dataset,generator,sensitive_attr) configs whose mean observed
    advantage exceeds the subset's global tau.

Instrument 1 (memorization 1-NN): A_full_measured_panel cohort, per-record preds via
  analysis_10e brute 1-NN over cached synth (band-encoded age to match the panel).
Instrument 2 (attribute-only CM): C_grid_cells ok cohort, phase4 conditional-mode.
Observed advantages are the PUBLISHED per-cell values (aia_advantage / qi_advantage).
No retraining; no .tex edits. Writes outputs_v3/phase4/taskC_*.csv.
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
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject")); OUT=REPO/"outputs_v3"/"phase4"
sys.path.insert(0,str(REPO/"scripts")); import analysis_10e as AE
SCR=Path(_bdma_paths.path(r"C:\Users\Kumail\AppData\Local\Temp\claude\680b45e8bf79f1ad\16c93cf4-35b8-4293-8d6c-6e1d9000a49f\scratchpad"))
src=(SCR/"phase4.py").read_text(encoding="utf-8"); cut=src.index('if "--smoke" in sys.argv')
P4={}; exec(compile(src[:cut],"phase4_defs","exec"),P4)
load_cell=P4["load_cell"]; cm_fit_predict=P4["cm_fit_predict"]; q_for=P4["q_for"]
B_PERM=1000; PERM_SEED=20260824; rng=np.random.default_rng(PERM_SEED)
AGE_EDGES=[25,35,45,55,65]; AGE_ATTR={("acs_pums","AGEP"),("uci_bank_marketing","age"),("uci_heart_disease","age")}
def _band(col): return np.digitize(pd.to_numeric(pd.Series(col),errors="coerce").to_numpy(float),AGE_EDGES,right=False)

def strat_null(ym,pm,yn,pn,B):
    S=np.concatenate([ym,yn]); correct=(np.concatenate([pm,pn])==S).astype(np.int64)
    nm=len(ym); member=np.zeros(len(S),bool); member[:nm]=True; classes=np.unique(S)
    def bacc(mask):
        tot=0.0; cnt=0
        for cl in classes:
            m=mask&(S==cl); t=int(m.sum())
            if t>0: tot+=correct[m].sum()/t; cnt+=1
        return tot/cnt if cnt else np.nan
    obs=bacc(member)-bacc(~member)
    mr=np.zeros((B,len(classes))); nr=np.zeros((B,len(classes)))
    mv=np.zeros(len(classes),bool); nv=np.zeros(len(classes),bool)
    for j,cl in enumerate(classes):
        idx=(S==cl); n_c=int(idx.sum()); corr_c=int(correct[idx].sum())
        n_mem_c=int(member[idx].sum()); n_non_c=n_c-n_mem_c; mv[j]=n_mem_c>0; nv[j]=n_non_c>0
        if n_mem_c>0 and n_non_c>0 and 0<corr_c<n_c:
            H=rng.hypergeometric(corr_c,n_c-corr_c,n_mem_c,size=B); mr[:,j]=H/n_mem_c; nr[:,j]=(corr_c-H)/n_non_c
        else:
            r=(corr_c/n_c) if n_c>0 else 0.0; mr[:,j]=r; nr[:,j]=r
    bm=mr[:,mv].mean(1) if mv.any() else np.full(B,np.nan)
    bn=nr[:,nv].mean(1) if nv.any() else np.full(B,np.nan)
    return obs,(bm-bn)

def mem_preds(ds,gen,eps,seed,attr):
    synth=AE.load_synth(REPO/"outputs_v2"/"grid",ds,gen,eps,seed)
    if synth is None: return None
    tr,te=AE.load_splits(ds,seed)
    lt=AE._resolve_attr(tr,attr); ln=AE._resolve_attr(te,attr); ls=AE._resolve_attr(synth,attr)
    if lt is None or ln is None or ls is None: return None
    y_mem,drop=lt; y_non,_=ln; y_syn,_=ls
    if (ds,attr) in AGE_ATTR: y_mem=_band(tr[attr]); y_non=_band(te[attr]); y_syn=_band(synth[attr])
    if len(np.unique(y_syn))<2: return None
    feat=[c for c in tr.columns if c not in drop and c in te.columns and c in synth.columns
          and str(c).lower() not in {"target","target_bin","label","y"}]
    Xm=tr[feat].astype(np.float32).to_numpy(); Xn=te[feat].astype(np.float32).to_numpy(); Xs=synth[feat].astype(np.float32).to_numpy()
    CAP=5000; r=np.random.default_rng(seed)
    if Xm.shape[0]>CAP: i=r.choice(Xm.shape[0],CAP,replace=False); Xm=Xm[i]; y_mem=y_mem[i]
    if Xn.shape[0]>CAP: i=r.choice(Xn.shape[0],CAP,replace=False); Xn=Xn[i]; y_non=y_non[i]
    if Xs.shape[0]>CAP: i=r.choice(Xs.shape[0],CAP,replace=False); Xs=Xs[i]; y_syn=y_syn[i]
    return y_mem,AE._brute_1nn_predict(Xs,y_syn,Xm),y_non,AE._brute_1nn_predict(Xs,y_syn,Xn)

def bca(x,nb=4000,s=PERM_SEED):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; n=len(x)
    if n<2: return float(x.mean()) if n else np.nan,np.nan,np.nan
    th=float(x.mean()); b=x[np.random.default_rng(s).integers(0,n,size=(nb,n))].mean(1)
    p=min(max(np.mean(b<th),1/(nb+1)),1-1/(nb+1)); z0=norm.ppf(p)
    jk=(x.sum()-x)/(n-1); jb=jk.mean(); den=6*(np.sum((jb-jk)**2)**1.5); ac=(np.sum((jb-jk)**3)/den) if den else 0.0
    f=lambda z: norm.cdf(z0+(z0+z)/(1-ac*(z0+z)))
    return th,float(np.percentile(b,100*f(norm.ppf(.025)))),float(np.percentile(b,100*f(norm.ppf(.975))))

def build(name,cell_iter,obs_col):
    draws=[]; meta=[]; t0=time.time(); nproc=0; nfail=0
    for key,preds in cell_iter:
        ds,gen,eps,seed,attr,obs_pub=key
        if preds is None: nfail+=1; continue
        ym,pm,yn,pn=preds
        if len(np.unique(ym))<2 and len(np.unique(yn))<2: nfail+=1; continue
        _,dr=strat_null(ym,pm,yn,pn,B_PERM)
        draws.append(dr); meta.append({"dataset":ds,"generator":gen,"epsilon":eps,"seed":seed,
                                        "sensitive_attr":attr,"obs":obs_pub})
        nproc+=1
        if nproc%300==0: print(f"  [{name}] {nproc} cells ({(time.time()-t0)/60:.1f}m)",flush=True)
    print(f"  [{name}] processed {nproc}, failed {nfail} ({(time.time()-t0)/60:.1f}m)",flush=True)
    return np.array(draws),pd.DataFrame(meta)   # draws: (ncells, B)

def subsets(name,draws,meta):
    rows=[]
    defs=[("FULL",set()),("drop_privbayes",{"dp_privbayes"}),("drop_pate_gan",{"pate_gan"}),
          ("drop_both",{"dp_privbayes","pate_gan"})]
    for lab,drop in defs:
        keep=~meta.generator.isin(drop)
        d=draws[keep.to_numpy()]; m=meta[keep]
        pooled=d.reshape(-1); t05=float(np.quantile(pooled,0.95)); t01=float(np.quantile(pooled,0.99))
        th,lo,hi=bca(m.obs.to_numpy(float))
        cfg=m.groupby(["dataset","generator","sensitive_attr"]).obs.mean().reset_index()
        n5=int((cfg.obs>t05).sum()); n1=int((cfg.obs>t01).sum())
        rows.append({"instrument":name,"subset":lab,"n_cells":int(keep.sum()),"n_configs":len(cfg),
                     "pooled_mean":th,"bca_lo":lo,"bca_hi":hi,"tau05":t05,"tau01":t01,
                     "configs_gt_tau05":n5,"configs_gt_tau01":n1,
                     "fpr05":float(np.mean(pooled>t05)),"fpr01":float(np.mean(pooled>t01))})
        print(f"  {name:18s} {lab:14s}: cells={int(keep.sum()):4d} mean={th:+.5f} [{lo:+.5f},{hi:+.5f}] "
              f"tau05={t05:+.4f} tau01={t01:+.4f} >t05={n5}/{len(cfg)} >t01={n1}/{len(cfg)}",flush=True)
    return rows

print("="*96); print("(C) LEAVE-GENERATOR-OUT  (stratified membership-perm tau; observed = published)"); print("="*96,flush=True)

# Instrument 1: memorization 1-NN
mem=pd.read_csv(OUT.parent/"phase2"/"A_full_measured_panel.csv"); mem=mem[~mem.is_degenerate.astype(bool)]
print(f"INSTRUMENT 1: memorization 1-NN  ({len(mem)} panel cells)",flush=True)
def mem_iter():
    for r in mem.itertuples():
        key=(r.dataset,r.generator,float(r.epsilon),int(r.seed),r.sensitive_attr,r.aia_advantage)
        yield key,mem_preds(r.dataset,r.generator,float(r.epsilon),int(r.seed),r.sensitive_attr)
d1,m1=build("mem",mem_iter(),"aia_advantage")

# Instrument 2: attribute-only CM
attr=pd.read_csv(OUT.parent/"phase2c"/"C_grid_cells.csv"); attr=attr[(attr.status=="ok")&(~attr.is_degenerate.astype(bool))]
print(f"INSTRUMENT 2: attribute-only CM  ({len(attr)} ok cells)",flush=True)
def attr_iter():
    for r in attr.itertuples():
        key=(r.dataset,r.generator,float(r.epsilon),int(r.seed),r.sensitive_attr,r.qi_advantage)
        c=load_cell(r.dataset,r.sensitive_attr,r.generator,float(r.epsilon),int(r.seed),q_for(r.dataset,r.sensitive_attr))
        if c is None: yield key,None; continue
        pm,pn=cm_fit_predict(c["prof_s"],c["ys"],c["prof_m"],c["prof_n"],c["lv"],c["pv"])
        yield key,(c["ym"],pm,c["yn"],pn)
d2,m2=build("attr",attr_iter(),"qi_advantage")

print("\n[SUBSET RESULTS]")
rows=subsets("memorization_1nn",d1,m1)+subsets("attribute_only_cm",d2,m2)
pd.DataFrame(rows).to_csv(OUT/"taskC_leave_generator_out.csv",index=False)
print("\nwrote taskC_leave_generator_out.csv")
