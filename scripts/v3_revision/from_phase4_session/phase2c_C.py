# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2c_C.py --project-root D:\myproject
"""Phase 2c - Part C: Q-based attribute-only advantage across the full grid,
with an independent permutation-null tau (for THIS attack) and an eps-trend.

For every (generator, dataset, eps, seed, sensitive attr) on cached synth: compute
the quasi-identifier-only advantage (conditional-mode attacker, Q = public pool\\S).
Quarantine degenerate cells (attacker predicts a single class). Build an independent
null by permuting the synth sensitive labels (breaks Q->S), many perms per cell,
pooled; tau = (1-alpha) quantile, realized FPR on held-out perms. Then frac>tau per
dataset/generator, the (dataset,generator,attr) corner, and slope vs log(eps).
Cached synth only; writes to outputs_v3/phase2c/.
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

REPO=Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v3"/"phase2c"; OUT.mkdir(parents=True,exist_ok=True)
GRID=REPO/"outputs_v2"/"grid"
CAP=5000; AGE_EDGES=[25,35,45,55,65]; B_PERM=100; PERM_SEED=20260813; OLD_FLOOR=0.0323
GENS=["dp_aim","mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"]
EPS=[0.5,1.0,2.0,3.0,5.0]; SEEDS=[11,22,33,44,55]

QI={
 "acs_pums":[("ageband","AGEP"),("ohe","SEX"),("ohe","RAC1P"),("ohe","MAR"),("ohe","NATIVITY")],
 "uci_adult":[("ageband","age"),("ohe","sex"),("ohe","race"),("ohe","native-country"),("ohe","marital-status")],
 "uci_bank_marketing":[("ageband","age"),("ohe","marital"),("ohe","job")],
 "oulad":[("ohe","gender"),("ohe","region"),("ohe","age_band"),("ohe","highest_education")],
 "uci_dropout":[("raw","Gender"),("ageband","Age at enrollment"),("raw","Marital status"),("raw","Nacionality"),("raw","International")],
 "uci_heart_disease":[("ageband","age"),("raw","sex")],
}
SENS={
 "acs_pums":["DIS"],"uci_adult":["marital-status","sex"],
 "uci_bank_marketing":["education"],"oulad":["disability","imd_band"],
 "uci_dropout":["Course","Gender","Nacionality"],
 "uci_heart_disease":["cp","sex","thal"],
}
def comp_str(df,kind,key):
    if kind=="ageband":
        v=pd.to_numeric(df[key],errors="coerce").to_numpy(float)
        return np.array(["b%d"%x for x in np.digitize(v,AGE_EDGES,right=False)])
    if kind=="raw": return df[key].astype(str).to_numpy() if key in df.columns else None
    cols=[c for c in df.columns if str(c).startswith(key+"_")]
    if not cols: return None
    idx=df[cols].astype(np.float32).to_numpy().argmax(1)
    return np.array([str(c)[len(key)+1:] for c in cols])[idx]
def q_for(ds,spec): return [(k,key) for (k,key) in QI[ds] if key!=spec]
def profiles(df,qi):
    comps=[comp_str(df,k,key) for (k,key) in qi]
    if any(c is None for c in comps): return None
    return np.array(["|".join(t) for t in zip(*[c.tolist() for c in comps])])
def label_str(df,spec):
    if spec in df.columns: return df[spec].astype(str).to_numpy()
    cols=[c for c in df.columns if str(c).startswith(spec+"_")]
    if not cols: return None
    idx=df[cols].astype(np.float32).to_numpy().argmax(1)
    return np.array([str(c)[len(spec)+1:] for c in cols])[idx]
def _code(a,v): return np.array([v[x] for x in a],dtype=np.int64)
def predict_table(ps,ys,P,K):
    M=np.zeros((P,K),dtype=np.int64); np.add.at(M,(ps,ys),1)
    g=int(np.bincount(ys,minlength=K).argmax()); pred=np.full(P,g,dtype=np.int64)
    seen=M.sum(1)>0; pred[seen]=M[seen].argmax(1); return pred
def fast_balacc(yt,yp):
    present=np.unique(yt); r=0.0
    for c in present: m=yt==c; r+=np.mean(yp[m]==c)
    return r/len(present)

_cache={}; _synth={}
def splits(ds,seed):
    if ds not in _cache:
        d=get_dataset(ds); _cache[ds]=(d.load_train(),d.load_test())
    tr,te=_cache[ds]; n=min(CAP,len(tr),len(te))
    return (tr.sample(n=n,random_state=seed).reset_index(drop=True),
            te.sample(n=n,random_state=seed).reset_index(drop=True))
def read_synth(p):
    if p not in _synth: _synth[p]=pd.read_csv(p)
    return _synth[p]

# ---- main grid pass + null ----
rows=[]; null_rows=[]; done=0
for ds in SENS:
    for gen in GENS:
        for eps in EPS:
            for seed in SEEDS:
                sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
                if not sp.exists():
                    for spec in SENS[ds]:
                        rows.append({"dataset":ds,"generator":gen,"epsilon":eps,"seed":seed,
                                     "sensitive_attr":spec,"status":"missing_synth"})
                    continue
                synth=read_synth(sp); tr,te=splits(ds,seed)
                for spec in SENS[ds]:
                    qi=q_for(ds,spec)
                    ps=profiles(synth,qi); pm=profiles(tr,qi); pn=profiles(te,qi)
                    ss=label_str(synth,spec); sm=label_str(tr,spec); sn=label_str(te,spec)
                    if any(v is None for v in [ps,pm,pn,ss,sm,sn]):
                        rows.append({"dataset":ds,"generator":gen,"epsilon":eps,"seed":seed,
                                     "sensitive_attr":spec,"status":"no_labels"}); continue
                    lv={v:i for i,v in enumerate(pd.unique(np.concatenate([ss,sm,sn])))}; K=len(lv)
                    pv={v:i for i,v in enumerate(pd.unique(np.concatenate([ps,pm,pn])))}; P=len(pv)
                    ys=_code(ss,lv); ym=_code(sm,lv); yn=_code(sn,lv)
                    pcs=_code(ps,pv); pcm=_code(pm,pv); pcn=_code(pn,pv)
                    if len(np.unique(ys))<2:
                        rows.append({"dataset":ds,"generator":gen,"epsilon":eps,"seed":seed,
                                     "sensitive_attr":spec,"status":"degenerate_synth_labels"}); continue
                    pred=predict_table(pcs,ys,P,K); predm=pred[pcm]; predn=pred[pcn]
                    bm=fast_balacc(ym,predm); bn=fast_balacc(yn,predn)
                    npc=int(len(np.unique(np.concatenate([predm,predn]))))
                    deg = npc<=1
                    rows.append({"dataset":ds,"generator":gen,"epsilon":eps,"seed":seed,
                                 "sensitive_attr":spec,"status":"ok","bal_mem":bm,"bal_non":bn,
                                 "qi_advantage":bm-bn,"n_pred_classes":npc,"n_true_classes":K,
                                 "is_degenerate":deg})
                    if not deg:
                        prng=np.random.default_rng(PERM_SEED+seed*131+abs(hash((ds,spec,gen)))%100000)
                        for b in range(B_PERM):
                            yp=prng.permutation(ys); pr=predict_table(pcs,yp,P,K)
                            adv=fast_balacc(ym,pr[pcm])-fast_balacc(yn,pr[pcn])
                            null_rows.append({"dataset":ds,"perm":b,"null_adv":float(adv)})
                done+=1
                if done%60==0: print("  processed",done,"grid cells",flush=True)
res=pd.DataFrame(rows); res.to_csv(OUT/"C_grid_cells.csv",index=False)
null=pd.DataFrame(null_rows); null.to_csv(OUT/"C_permutation_null.csv",index=False)
ok=res[res.status=="ok"].copy()
clean=ok[~ok.is_degenerate].copy()
print("\ngrid cells: %d ok, %d degenerate(constant-pred), %d non-ok; null draws=%d"%(
    len(ok),int(ok.is_degenerate.sum()),len(res)-len(ok),len(null)))

# ---- independent tau + realized FPR (even/odd held-out) ----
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
               "frac>tau05":exf(s.qi_advantage,TAU05),"frac>tau01":exf(s.qi_advantage,TAU01),
               "frac>old":exf(s.qi_advantage,OLD_FLOOR)})
for gn,s in clean.groupby("generator"):
    rx.append({"scope":"gen:"+gn,"n":len(s),"mean_adv":float(s.qi_advantage.mean()),
               "frac>tau05":exf(s.qi_advantage,TAU05),"frac>tau01":exf(s.qi_advantage,TAU01),
               "frac>old":exf(s.qi_advantage,OLD_FLOOR)})
rx.append({"scope":"POOLED","n":len(clean),"mean_adv":float(clean.qi_advantage.mean()),
           "frac>tau05":exf(clean.qi_advantage,TAU05),"frac>tau01":exf(clean.qi_advantage,TAU01),
           "frac>old":exf(clean.qi_advantage,OLD_FLOOR)})
reexp=pd.DataFrame(rx); reexp.to_csv(OUT/"C_frac_over_tau.csv",index=False)

g=clean.groupby(["dataset","generator","sensitive_attr"]).agg(
    n=("qi_advantage","size"),mean_adv=("qi_advantage","mean")).reset_index()
g["mean>tau05"]=g.mean_adv>TAU05; g["mean>tau01"]=g.mean_adv>TAU01
g.sort_values("mean_adv",ascending=False).to_csv(OUT/"C_config_corner.csv",index=False)

# ---- eps-trend slope vs log(eps) per dataset (pooled over gen/attr/seed) ----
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
nn05=int(g['mean>tau05'].sum()); nn01=int(g['mean>tau01'].sum())
print(f"\nCONFIG corner: configs={len(g)}  mean_adv>tau05={nn05}  mean_adv>tau01={nn01}")
print(g.sort_values('mean_adv',ascending=False).head(10).to_string(index=False))
print("\n"+"="*92); print("eps-trend: slope of Q-advantage vs log(eps)"); print("="*92)
for _,r in trend.iterrows():
    print(f"  {r.dataset:20s} n={int(r.n):>4d} slope={f(r.slope_vs_logeps)} CI=[{f(r.ci_lo)},{f(r.ci_hi)}] sig={'YES' if r.sig else 'no'}")
print("\nwrote C_* to",OUT)
