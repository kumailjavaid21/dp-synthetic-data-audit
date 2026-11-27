# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2b_A.py --project-root D:\myproject
"""Phase 2b - Part A: de-circularized detection threshold tau.

Independent null for Adv_AIA by permuting the sensitive attribute labels under
the SAME harness (reuses the P4 shuffle idea from analysis_11_track_b2.run_cell:
y_syn = rng.permutation(y_syn)), many permutations per cell. Because permuting
y_syn does NOT move nearest neighbours, we compute the 1-NN index map once per
cell and relabel for each permutation (fast, exact).

tau = (1-alpha) quantile of the pooled independent null; realized FPR measured on
held-out permutations. Then re-express Phase-2a results against tau with the
three hygiene adjustments. Writes to outputs_v3/phase2b/. Cached synth only.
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

REPO=Path(_bdma_paths.path(r"D:\myproject"));
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v3"/"phase2b"; OUT.mkdir(parents=True,exist_ok=True)
GRID=REPO/"outputs_v2"/"grid"
PANEL=pd.read_csv(REPO/"outputs_v3"/"phase2"/"A_full_measured_panel.csv")
OLD_FLOOR=0.0323; CAP=5000; B_PERM=100; PERM_SEED=20260811

AGE_EDGES=[25,35,45,55,65]
AGE_ATTR={("acs_pums","AGEP"),("uci_bank_marketing","age"),("uci_heart_disease","age")}

def band_encode(x):
    v=pd.to_numeric(pd.Series(x),errors="coerce").to_numpy(float)
    return np.digitize(v,AGE_EDGES,right=False).astype(np.int64)
def _resolve_attr(df,spec):
    if spec in df.columns:
        u=sorted(set(df[spec].astype(str).tolist()))
        return np.asarray(pd.Categorical(df[spec].astype(str),categories=u).codes),[spec]
    ohe=[c for c in df.columns if str(c).startswith(spec+"_")]
    if not ohe: return None
    return df[ohe].astype(np.float32).to_numpy().argmax(1).astype(np.int64),ohe
def encode(ds,spec,df):
    if (ds,spec) in AGE_ATTR: return band_encode(df[spec]),[spec]
    return _resolve_attr(df,spec)
def nn_index(X_syn,Xq,batch=500):
    nq=Xq.shape[0]; out=np.empty(nq,dtype=np.int64); ss=(X_syn*X_syn).sum(1)
    for i in range(0,nq,batch):
        j=min(i+batch,nq); q=Xq[i:j]
        d=(q*q).sum(1,keepdims=True)+ss[None,:]-2*(q@X_syn.T); out[i:j]=np.argmin(d,1)
    return out

_cache={}
def splits(ds,seed):
    if ds not in _cache:
        d=get_dataset(ds); _cache[ds]=(d.load_train(),d.load_test())
    tr,te=_cache[ds]; n=min(CAP,len(tr),len(te))
    return (tr.sample(n=n,random_state=seed).reset_index(drop=True),
            te.sample(n=n,random_state=seed).reset_index(drop=True))

# only non-degenerate cells (we apply tau to these)
norm=PANEL[~PANEL.is_degenerate][["dataset","generator","epsilon","seed","sensitive_attr"]].drop_duplicates()
keys=set(map(tuple,norm.to_numpy()))

null_rows=[]; done=0
for (ds,gen,eps,seed),grp in norm.groupby(["dataset","generator","epsilon","seed"]):
    sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
    if not sp.exists(): continue
    synth=pd.read_csv(sp); tr,te=splits(ds,seed)
    for spec in grp.sensitive_attr.tolist():
        lm=encode(ds,spec,tr); ln=encode(ds,spec,te); ls=encode(ds,spec,synth)
        if lm is None or ln is None or ls is None: continue
        y_mem,drop=lm; y_non,_=ln; y_syn,_=ls
        feat=[c for c in tr.columns if c in te.columns and c in synth.columns and c not in drop
              and str(c).lower() not in {"target","target_bin","label","y"}]
        X_mem=tr[feat].astype(np.float32).to_numpy(); X_non=te[feat].astype(np.float32).to_numpy()
        X_syn=synth[feat].astype(np.float32).to_numpy()
        if (~np.isfinite(X_syn)).any(): continue
        rng=np.random.default_rng(seed)
        if X_syn.shape[0]>CAP:
            idx=rng.choice(X_syn.shape[0],size=CAP,replace=False); X_syn=X_syn[idx]; y_syn=y_syn[idx]
        if len(np.unique(y_syn))<2: continue
        im=nn_index(X_syn,X_mem); ino=nn_index(X_syn,X_non)
        prng=np.random.default_rng(PERM_SEED + seed*131 + abs(hash((ds,spec,gen)))%100000)
        for b in range(B_PERM):
            perm=prng.permutation(y_syn)
            adv=balanced_accuracy_score(y_mem,perm[im])-balanced_accuracy_score(y_non,perm[ino])
            null_rows.append({"dataset":ds,"generator":gen,"epsilon":eps,"seed":seed,
                              "sensitive_attr":spec,"perm":b,"null_adv":float(adv)})
    done+=1
    if done%30==0: print("  processed",done,"cells",flush=True)
null=pd.DataFrame(null_rows); null.to_parquet(OUT/"A_permutation_null.parquet") if False else null.to_csv(OUT/"A_permutation_null.csv",index=False)
print("null draws:",len(null))

# ---- tau (global) + realized FPR (held-out perms) ----
def tau_and_fpr(arr, alpha):
    a=np.sort(arr); tau=float(np.quantile(a,1-alpha))
    return tau
allnull=null.null_adv.to_numpy()
# held-out FPR: even perms -> fit tau, odd perms -> measure
fit=null[null.perm%2==0].null_adv.to_numpy(); hold=null[null.perm%2==1].null_adv.to_numpy()
res_tau=[]
for alpha in [0.05,0.01]:
    tau_g=float(np.quantile(allnull,1-alpha))
    tau_fit=float(np.quantile(fit,1-alpha)); fpr=float(np.mean(hold>tau_fit))
    res_tau.append({"alpha":alpha,"tau_global":tau_g,"tau_heldout_fit":tau_fit,
                    "realized_fpr_heldout":fpr,"old_floor":OLD_FLOOR})
tau_df=pd.DataFrame(res_tau); tau_df.to_csv(OUT/"A_tau_values.csv",index=False)
TAU05=tau_df[tau_df.alpha==0.05].tau_global.iloc[0]
TAU01=tau_df[tau_df.alpha==0.01].tau_global.iloc[0]

# per-dataset tau (exposes heart small-n wide null)
pdt=[]
for ds,s in null.groupby("dataset"):
    pdt.append({"dataset":ds,"tau05":float(np.quantile(s.null_adv,0.95)),
                "tau01":float(np.quantile(s.null_adv,0.99)),
                "null_std":float(s.null_adv.std()),"n_draws":len(s)})
pdt_df=pd.DataFrame(pdt); pdt_df.to_csv(OUT/"A_tau_per_dataset.csv",index=False)

# ---- re-express Phase-2a real results against tau ----
real=PANEL[~PANEL.is_degenerate].copy()
real["heart_age"]=(real.dataset=="uci_heart_disease")&(real.sensitive_attr=="age")
# hygiene (i): drop heart/age
realx=real[~real.heart_age].copy()

def exfrac(a,thr):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; return float(np.mean(x>thr))
rows=[]
for ds,s in realx.groupby("dataset"):
    rows.append({"scope":ds,"n":len(s),"frac>tau05":exfrac(s.aia_advantage,TAU05),
                 "frac>tau01":exfrac(s.aia_advantage,TAU01),"frac>oldfloor":exfrac(s.aia_advantage,OLD_FLOOR)})
for gn,s in realx.groupby("generator"):
    rows.append({"scope":"gen:"+gn,"n":len(s),"frac>tau05":exfrac(s.aia_advantage,TAU05),
                 "frac>tau01":exfrac(s.aia_advantage,TAU01),"frac>oldfloor":exfrac(s.aia_advantage,OLD_FLOOR)})
rows.append({"scope":"POOLED(excl heart/age)","n":len(realx),"frac>tau05":exfrac(realx.aia_advantage,TAU05),
             "frac>tau01":exfrac(realx.aia_advantage,TAU01),"frac>oldfloor":exfrac(realx.aia_advantage,OLD_FLOOR)})
reexp=pd.DataFrame(rows); reexp.to_csv(OUT/"A_reexpressed_frac.csv",index=False)

# config-level corner vs tau
g=realx.groupby(["dataset","generator","sensitive_attr"]).agg(
    n=("aia_advantage","size"),mean_adv=("aia_advantage","mean")).reset_index()
g["mean_adv>tau05"]=g.mean_adv>TAU05; g["mean_adv>tau01"]=g.mean_adv>TAU01; g["mean_adv>oldfloor"]=g.mean_adv>OLD_FLOOR
g.sort_values("mean_adv",ascending=False).to_csv(OUT/"A_config_corner_vs_tau.csv",index=False)

# (ii) dp_privbayes stratified by dataset
pb=realx[realx.generator=="dp_privbayes"].groupby("dataset").agg(
    n=("aia_advantage","size"),mean_adv=("aia_advantage","mean"),
    frac_tau05=("aia_advantage",lambda s:exfrac(s,TAU05))).reset_index()

def f(x,p=5): return f"{x:+.{p}f}" if isinstance(x,(int,float,np.floating)) and np.isfinite(x) else str(x)
print("\n"+"="*92); print("A. INDEPENDENT (permutation) tau vs circular floor 0.0323"); print("="*92)
for _,r in tau_df.iterrows():
    print(f"  alpha={r.alpha:.2f}: tau_independent={f(r.tau_global,4)}  (heldout fit {f(r.tau_heldout_fit,4)}, "
          f"realized FPR={r.realized_fpr_heldout:.4f})   vs old circular floor +0.0323")
print("\n  per-dataset null tau (exposes small-n width):")
for _,r in pdt_df.iterrows():
    print(f"    {r.dataset:20s} tau05={f(r.tau05,4)} tau01={f(r.tau01,4)} null_std={r.null_std:.4f} n={int(r.n_draws)}")
print("\n"+"="*92); print(f"RE-EXPRESSED vs independent tau05={f(TAU05,4)} tau01={f(TAU01,4)} (heart/age EXCLUDED)"); print("="*92)
print(f"{'scope':26s} {'n':>5s} {'frac>tau05':>10s} {'frac>tau01':>10s} {'frac>old0.0323':>14s}")
for _,r in reexp.iterrows():
    print(f"{r.scope:26s} {int(r.n):>5d} {r['frac>tau05']:>10.3f} {r['frac>tau01']:>10.3f} {r['frac>oldfloor']:>14.3f}")
print("\nCONFIG corner vs independent tau (mean adv per dataset,gen,attr):")
nn05=int(g['mean_adv>tau05'].sum()); nn01=int(g['mean_adv>tau01'].sum())
print(f"  configs={len(g)}  mean_adv>tau05={nn05}  mean_adv>tau01={nn01}  mean_adv>old0.0323={int(g['mean_adv>oldfloor'].sum())}")
print(g.sort_values('mean_adv',ascending=False).head(8).to_string(index=False))
print("\n(ii) dp_privbayes stratified by dataset (is elevation inherited from small/noisy ds?):")
print(pb.to_string(index=False))
print("\n(iii) oulad flagged as uninformative-target null (TSTR AUC ~0.52 from Phase 2a).")
print("\nwrote A_* to",OUT)
