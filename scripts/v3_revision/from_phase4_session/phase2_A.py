# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2_A.py --project-root D:\myproject
"""Phase 2 - Part A: MEASURED degeneracy for all NON-age attributes.

Re-runs the exact member-vs-non-member 1-NN AIA harness (faithful to
analysis_10e.py / analysis_11_track_a.py) on cached synth, recording per cell
n_pred_classes (distinct predicted labels), n_true_classes, per-side n, and
BalAcc. Validates recomputed BalAcc against the committed per-cell CSVs, then
reclassifies with a MEASURED rule and recomputes tie-robust summaries.
Writes to outputs_v3/phase2/. Reuses cached synth; no retraining; read-only
w.r.t. committed data.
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
from sklearn.metrics import balanced_accuracy_score

REPO = Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
from dp_tabaudit.datasets import get_dataset

OUT = REPO / "outputs_v3" / "phase2"; OUT.mkdir(parents=True, exist_ok=True)
GRID = REPO / "outputs_v2" / "grid"
P1 = REPO / "outputs_v3" / "phase1"
NOISE_P99 = 0.0323; N_BOOT = 10000; CI_SEED = 20260810

NONAGE = {
    "acs_pums":["DIS"], "uci_adult":["marital-status","sex"],
    "uci_bank_marketing":["education"], "oulad":["disability","imd_band"],
    "uci_dropout":["Course","Gender","Nacionality"],
    "uci_heart_disease":["cp","sex","thal"],
}
GENS=["dp_aim","mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"]
EPS=[0.5,1.0,2.0,3.0,5.0]; SEEDS=[11,22,33,44,55]; CAP=5000

def _resolve_attr(df, spec):
    if spec in df.columns:
        u = sorted(set(df[spec].astype(str).tolist()))
        y = np.asarray(pd.Categorical(df[spec].astype(str), categories=u).codes)
        return y, [spec]
    ohe = [c for c in df.columns if str(c).startswith(spec + "_")]
    if not ohe: return None
    y = df[ohe].astype(np.float32).to_numpy().argmax(axis=1).astype(np.int64)
    return y, ohe

def _nn(X_syn,y_syn,Xq,batch=500):
    nq=Xq.shape[0]; out=np.empty(nq,dtype=y_syn.dtype); ss=(X_syn*X_syn).sum(1)
    for i in range(0,nq,batch):
        j=min(i+batch,nq); q=Xq[i:j]
        d=(q*q).sum(1,keepdims=True)+ss[None,:]-2*(q@X_syn.T)
        out[i:j]=y_syn[np.argmin(d,1)]
    return out

_cache={}
def splits(ds,seed):
    if ds not in _cache:
        d=get_dataset(ds); _cache[ds]=(d.load_train(),d.load_test())
    tr,te=_cache[ds]; n=min(CAP,len(tr),len(te))
    return (tr.sample(n=n,random_state=seed).reset_index(drop=True),
            te.sample(n=n,random_state=seed).reset_index(drop=True))

def cell(ds,spec,gen,eps,seed,synth):
    tr,te=splits(ds,seed)
    lm=_resolve_attr(tr,spec); ln=_resolve_attr(te,spec); ls=_resolve_attr(synth,spec)
    if lm is None or ln is None or ls is None: return {"status":"no_labels"}
    y_mem,drop=lm; y_non,_=ln; y_syn,_=ls
    if len(np.unique(y_syn))<2: return {"status":"degenerate_synth_labels","n_syn_classes":int(len(np.unique(y_syn)))}
    feat=[c for c in tr.columns if c in te.columns and c in synth.columns and c not in drop
          and str(c).lower() not in {"target","target_bin","label","y"}]
    if not feat: return {"status":"no_features"}
    X_mem=tr[feat].astype(np.float32).to_numpy(); X_non=te[feat].astype(np.float32).to_numpy()
    X_syn=synth[feat].astype(np.float32).to_numpy()
    if (~np.isfinite(X_syn)).any(): return {"status":"nonfinite_synth_features"}
    rng=np.random.default_rng(seed)
    if X_syn.shape[0]>CAP:
        idx=rng.choice(X_syn.shape[0],size=CAP,replace=False); X_syn=X_syn[idx]; y_syn=y_syn[idx]
    pm=_nn(X_syn,y_syn,X_mem); pn=_nn(X_syn,y_syn,X_non)
    bm=float(balanced_accuracy_score(y_mem,pm)); bn=float(balanced_accuracy_score(y_non,pn))
    npc=int(len(np.unique(np.concatenate([pm,pn]))))
    return {"status":"ok","bal_mem":bm,"bal_non":bn,"aia_advantage":bm-bn,
            "n_mem":int(len(y_mem)),"n_non":int(len(y_non)),
            "n_true_classes":int(len(np.union1d(y_mem,y_non))),
            "n_pred_classes":npc,"n_pred_classes_mem":int(len(np.unique(pm))),
            "n_pred_classes_non":int(len(np.unique(pn))),
            "n_syn_classes":int(len(np.unique(y_syn)))}

rows=[]
for ds,specs in NONAGE.items():
    for gen in GENS:
        for eps in EPS:
            for seed in SEEDS:
                sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
                if not sp.exists():
                    for spec in specs:
                        rows.append({"status":"missing_synth","dataset":ds,"sensitive_attr":spec,
                                     "generator":gen,"epsilon":eps,"seed":seed}); continue
                    continue
                synth=pd.read_csv(sp)
                for spec in specs:
                    r=cell(ds,spec,gen,eps,seed,synth)
                    r.update({"dataset":ds,"sensitive_attr":spec,"generator":gen,"epsilon":eps,"seed":seed})
                    rows.append(r)
res=pd.DataFrame(rows)
res.to_csv(OUT/"A_nonage_measured_cells.csv",index=False)

# ---- validate against committed BalAcc ----
e=pd.read_csv(REPO/"outputs_v2/exhibits_8b/10E_dp_grid_aia.csv").rename(columns={"n_classes_synth":"n_classes"})
a=pd.read_csv(REPO/"outputs_v2/exhibits_8b/11TA_dp_grid_aia.csv")
comm=pd.concat([e[["dataset","generator","epsilon","seed","sensitive_attr","bal_mem","bal_non"]],
                a[["dataset","generator","epsilon","seed","sensitive_attr","bal_mem","bal_non"]]],ignore_index=True)
ok=res[res.status=="ok"].merge(comm,on=["dataset","generator","epsilon","seed","sensitive_attr"],
                               suffixes=("_new","_old"))
ok["d_mem"]=(ok.bal_mem_new-ok.bal_mem_old).abs(); ok["d_non"]=(ok.bal_non_new-ok.bal_non_old).abs()
n_match=int(((ok.d_mem<1e-6)&(ok.d_non<1e-6)).sum())
print("VALIDATION vs committed: matched %d/%d cells (max|dmem|=%.2e max|dnon|=%.2e)"%(
      n_match,len(ok),ok.d_mem.max(),ok.d_non.max()))

# ---- MEASURED reclassification ----
def classify(r):
    if r["status"]!="ok": return r["status"]
    if (r["n_pred_classes"]<=1) or (r["bal_mem"]==0.0 and r["bal_non"]==0.0):
        return "degenerate_constant_predictor"
    return "normal"
res["cell_class"]=res.apply(classify,axis=1)
okc=res[res.status=="ok"].copy()
print("\nMEASURED class counts (non-age OK cells):")
print(okc.cell_class.value_counts().to_string())
print("\nconstant-predictor rate by (dataset, generator):")
cc=okc.groupby(["dataset","generator"]).apply(
    lambda s: pd.Series({"n":len(s),"const":(s.cell_class=='degenerate_constant_predictor').sum()}),
    include_groups=False).reset_index()
cc["rate"]=(cc["const"]/cc["n"]).round(3)
print(cc.to_string(index=False))

# ---- build EXACT full panel = re-encoded age (phase1 step4) + measured non-age ----
age=pd.read_csv(P1/"step4_5"/"step4_reencoded_aia.csv")
age=age[age.status=="ok"].copy()
age["n_pred_classes"]=age[["n_pred_classes_mem","n_pred_classes_non"]].max(axis=1)
age["cell_class"]=np.where((age.n_pred_classes_mem<=1)&(age.n_pred_classes_non<=1),
                           "degenerate_constant_predictor","normal")
cols=["dataset","generator","epsilon","seed","sensitive_attr","bal_mem","bal_non",
      "aia_advantage","n_pred_classes","cell_class"]
panel=pd.concat([age[cols], okc[cols]],ignore_index=True)
panel["is_degenerate"]=panel.cell_class!="normal"
panel.to_csv(OUT/"A_full_measured_panel.csv",index=False)

# ---- tie-robust summaries with MEASURED quarantine ----
def _bi(n,nb,s): return np.random.default_rng(s).integers(0,n,size=(nb,n))
def bca(a,nb=N_BOOT,s=CI_SEED,al=0.05):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; n=len(x)
    if n<2: return (float(x.mean()) if n else np.nan,np.nan,np.nan)
    th=float(x.mean()); b=x[_bi(n,nb,s)].mean(1)
    p=min(max(np.mean(b<th),1/(nb+1)),1-1/(nb+1)); z0=norm.ppf(p)
    jk=(x.sum()-x)/(n-1); jb=jk.mean(); den=6*(np.sum((jb-jk)**2)**1.5); ac=(np.sum((jb-jk)**3)/den) if den else 0
    f=lambda z: norm.cdf(z0+(z0+z)/(1-ac*(z0+z)))
    return th,float(np.percentile(b,100*f(norm.ppf(al/2)))),float(np.percentile(b,100*f(norm.ppf(1-al/2))))
def hl(a):
    x=np.asarray(a,float); x=x[np.isfinite(x)]
    if not len(x): return np.nan
    i,j=np.triu_indices(len(x),0); return float(np.median((x[i]+x[j])/2))
def ff(a,t=NOISE_P99):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; return float(np.mean(np.abs(x)>t)) if len(x) else np.nan
def summ(a):
    m,lo,hi=bca(a); return dict(n=int(np.sum(np.isfinite(a))),mean=m,bca_lo=lo,bca_hi=hi,
        hl=hl(a),frac_fl=ff(a),excl0=(lo>0)or(hi<0),gt_floor=abs(m)>NOISE_P99)
clean=panel[~panel.is_degenerate]
S=[]
for ds,s in clean.groupby("dataset"): S.append({"scope_type":"dataset","scope":ds,**summ(s.aia_advantage.to_numpy())})
for gn,s in clean.groupby("generator"): S.append({"scope_type":"generator","scope":gn,**summ(s.aia_advantage.to_numpy())})
S.append({"scope_type":"pooled","scope":"POOLED_ALL",**summ(clean.aia_advantage.to_numpy())})
summ_df=pd.DataFrame(S); summ_df.to_csv(OUT/"A_measured_summaries.csv",index=False)

def f(x,p=5): return f"{x:+.{p}f}" if isinstance(x,(int,float,np.floating)) and np.isfinite(x) else str(x)
print("\n"+"="*96); print("A. MEASURED-QUARANTINE SUMMARIES (exact classification; degenerate excluded)")
print("   panel cells=%d normal=%d degenerate=%d"%(len(panel),int((~panel.is_degenerate).sum()),int(panel.is_degenerate.sum())))
print("="*96)
print(f"{'scope_type':12s} {'scope':22s} {'n':>4s} {'mean':>10s} {'BCa CI':>24s} {'HL':>9s} {'excl0':>5s} {'>fl':>4s} {'frac>fl':>7s}")
for _,r in summ_df.iterrows():
    print(f"{r.scope_type:12s} {r.scope:22s} {int(r.n):>4d} {f(r['mean']):>10s} [{f(r.bca_lo)},{f(r.bca_hi)}] "
          f"{f(r.hl):>9s} {('YES' if r.excl0 else 'no'):>5s} {('YES' if r.gt_floor else 'no'):>4s} {r.frac_fl:>7.3f}")
pooled=summ_df[summ_df.scope=="POOLED_ALL"].iloc[0]
print("\n>>> POOLED CI under EXACT classification: mean=%s BCa=[%s,%s] excludes_zero=%s exceeds_floor=%s"%(
    f(pooled['mean']),f(pooled.bca_lo),f(pooled.bca_hi),pooled.excl0,pooled.gt_floor))
print("wrote A_* to",OUT)
