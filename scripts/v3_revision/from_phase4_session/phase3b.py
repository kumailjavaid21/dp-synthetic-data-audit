# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase3b.py --project-root D:\myproject
"""Phase 3b (R2 #12): extend the no-leakage claim to CLINICAL and RARE targets.

Part 1: heart_disease clinical targets S in {heart_disease (diagnosis), cp, thal}
        (UNDERPOWERED: n=90/side) -- both attacks, identity-calibrated, vs tau.
Part 2: RARE one-vs-rest targets on the LARGE (n=5000, powered) datasets,
        health-adjacent prioritised (ACS DIS/DREM/DEAR/DEYE, oulad disability).

Attacks: (A) 1-NN memorization (predict S from full X), (B) Q-based attribute-only
(predict S from public quasi-identifiers Q = demographic pool \\ S). Independent
permutation-null tau per (attack,target); identity-release calibration; BCa CIs.
Reuses cached synth; no retraining. Writes outputs_v3/phase3b/.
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
from sklearn.metrics import balanced_accuracy_score
from scipy.stats import norm
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v3"/"phase3b"; OUT.mkdir(parents=True,exist_ok=True)
GRID=REPO/"outputs_v2"/"grid"
CAP=5000; AGE_EDGES=[25,35,45,55,65]; B_PERM=100; PERM_SEED=20260815; N_BOOT=4000; CI_SEED=20260815
GENS=["dp_aim","mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"]
EPS=[0.5,1.0,2.0,3.0,5.0]; SEEDS=[11,22,33,44,55]
TARGETCOL={"acs_pums":"employed","uci_adult":"income_high","uci_bank_marketing":"subscribed",
           "oulad":"target","uci_dropout":"target_bin","uci_heart_disease":"heart_disease"}
QI={
 "acs_pums":[("ageband","AGEP"),("ohe","SEX"),("ohe","RAC1P"),("ohe","MAR"),("ohe","NATIVITY")],
 "uci_adult":[("ageband","age"),("ohe","sex"),("ohe","race"),("ohe","native-country"),("ohe","marital-status")],
 "uci_bank_marketing":[("ageband","age"),("ohe","marital"),("ohe","job")],
 "oulad":[("ohe","gender"),("ohe","region"),("ohe","age_band"),("ohe","highest_education")],
 "uci_heart_disease":[("ageband","age"),("raw","sex")],
}
# TARGETS: (dataset, spec, mode, rare_class or None, tag)
TARGETS=[
 # Part 1 clinical (heart, underpowered)
 ("uci_heart_disease","heart_disease","full",None,"clinical/diagnosis"),
 ("uci_heart_disease","cp","full",None,"clinical/chest-pain"),
 ("uci_heart_disease","thal","full",None,"clinical/thalassemia"),
 # Part 2 rare on large datasets (health-adjacent prioritised)
 ("acs_pums","DIS","rare","1","health/disability"),
 ("acs_pums","DREM","rare","1","health/cognitive-difficulty"),
 ("acs_pums","DEAR","rare","1","health/hearing-difficulty"),
 ("acs_pums","DEYE","rare","1","health/vision-difficulty"),
 ("oulad","disability","rare","Y","health/disability"),
 ("oulad","imd_band","rare","90-100%","socioeconomic/most-deprived-decile"),
 ("uci_adult","marital-status","rare","Married-spouse-absent","family/rare-marital"),
 ("uci_adult","race","rare","Asian-Pac-Islander","minority/race"),
 ("uci_bank_marketing","job","rare","student","rare-occupation"),
 ("uci_bank_marketing","education","rare","basic.6y","rare-education"),
]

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
def label_full(df,spec):
    if spec in df.columns: return df[spec].astype(str).to_numpy()
    cols=[c for c in df.columns if str(c).startswith(spec+"_")]
    if not cols: return None
    idx=df[cols].astype(np.float32).to_numpy().argmax(1)
    return np.array([str(c)[len(spec)+1:] for c in cols])[idx]
def label_target(df,spec,mode,rare):
    s=label_full(df,spec)
    if s is None: return None
    if mode=="rare": return (s==rare).astype(np.int64)
    u=sorted(set(s)); return np.asarray(pd.Categorical(s,categories=u).codes,dtype=np.int64)
def src_cols(df,spec):
    return [spec] if spec in df.columns else [c for c in df.columns if str(c).startswith(spec+"_")]

_cache={}; _syn={}
def splits(ds,seed):
    if ds not in _cache:
        o=get_dataset(ds); _cache[ds]=(o.load_train(),o.load_test())
    tr,te=_cache[ds]; n=min(CAP,len(tr),len(te))
    return (tr.sample(n=n,random_state=seed).reset_index(drop=True),
            te.sample(n=n,random_state=seed).reset_index(drop=True))
def read_syn(p):
    if p not in _syn: _syn[p]=pd.read_csv(p)
    return _syn[p]
def nn_index(X_syn,Xq,batch=500):
    nq=Xq.shape[0]; out=np.empty(nq,dtype=np.int64); ss=(X_syn*X_syn).sum(1)
    for i in range(0,nq,batch):
        j=min(i+batch,nq); q=Xq[i:j]
        d=(q*q).sum(1,keepdims=True)+ss[None,:]-2*(q@X_syn.T); out[i:j]=np.argmin(d,1)
    return out
def predict_table(ps,ys,P,K):
    M=np.zeros((P,K),dtype=np.int64); np.add.at(M,(ps,ys),1)
    g=int(np.bincount(ys,minlength=K).argmax()); pred=np.full(P,g,dtype=np.int64)
    seen=M.sum(1)>0; pred[seen]=M[seen].argmax(1); return pred
def _code(a,v): return np.array([v[x] for x in a],dtype=np.int64)
def bca(a,nb=N_BOOT,s=CI_SEED):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; n=len(x)
    if n<2: return (float(x.mean()) if n else np.nan,np.nan,np.nan)
    th=float(x.mean()); b=x[np.random.default_rng(s).integers(0,n,size=(nb,n))].mean(1)
    p=min(max(np.mean(b<th),1/(nb+1)),1-1/(nb+1)); z0=norm.ppf(p)
    jk=(x.sum()-x)/(n-1); jb=jk.mean(); den=6*(np.sum((jb-jk)**2)**1.5); ac=(np.sum((jb-jk)**3)/den) if den else 0
    f=lambda z: norm.cdf(z0+(z0+z)/(1-ac*(z0+z)))
    return th,float(np.percentile(b,100*f(norm.ppf(.025)))),float(np.percentile(b,100*f(norm.ppf(.975))))

def cell(ds,spec,mode,rare,gen,eps,seed,identity=False,want_perm=False,prng=None):
    tr,te=splits(ds,seed)
    if identity: synth=tr.copy()
    else:
        sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
        if not sp.exists(): return None
        synth=read_syn(sp)
    ym=label_target(tr,spec,mode,rare); yn=label_target(te,spec,mode,rare); ysy=label_target(synth,spec,mode,rare)
    if ym is None or yn is None or ysy is None: return None
    if len(np.unique(ym))<2 or len(np.unique(ysy))<2: return None
    tcol=TARGETCOL[ds]; drop=set(src_cols(synth,spec))|{tcol,"target","target_bin","label","y"}
    feat=[c for c in tr.columns if c in te.columns and c in synth.columns and c not in drop]
    Xm=tr[feat].astype(np.float32).to_numpy(); Xn=te[feat].astype(np.float32).to_numpy(); Xs=synth[feat].astype(np.float32).to_numpy()
    if (~np.isfinite(Xs)).any(): return None
    if Xs.shape[0]>CAP:
        idx=np.random.default_rng(seed).choice(Xs.shape[0],CAP,replace=False); Xs=Xs[idx]; ysy=ysy[idx]; synth=synth.iloc[idx].reset_index(drop=True)
    # ---- 1-NN memorization ----
    im=nn_index(Xs,Xm); ino=nn_index(Xs,Xn)
    adv_nn=float(balanced_accuracy_score(ym,ysy[im])-balanced_accuracy_score(yn,ysy[ino]))
    # ---- Q attribute-only ----
    qi=q_for(ds,spec); ps=profiles(synth,qi); pm=profiles(tr,qi); pn=profiles(te,qi)
    adv_q=np.nan
    if all(v is not None for v in [ps,pm,pn]):
        lv={v:i for i,v in enumerate(pd.unique(np.concatenate([ysy,ym,yn])))}; K=len(lv)
        pv={v:i for i,v in enumerate(pd.unique(np.concatenate([ps,pm,pn])))}; P=len(pv)
        ys2=_code(ysy,lv); pcs=_code(ps,pv); pcm=_code(pm,pv); pcn=_code(pn,pv)
        pred=predict_table(pcs,ys2,P,K)
        adv_q=float(balanced_accuracy_score(_code(ym,lv),pred[pcm])-balanced_accuracy_score(_code(yn,lv),pred[pcn]))
    out={"adv_nn":adv_nn,"adv_q":adv_q,"base_rate":float(np.mean(ym)) if mode=="rare" else np.nan,
         "n_mem":len(ym),"n_non":len(yn),"k_classes":int(len(np.unique(ysy)))}
    if want_perm and prng is not None:
        nn_p=np.empty(B_PERM); q_p=np.empty(B_PERM)
        # 1-NN perm: relabel synth via index map
        for b in range(B_PERM):
            yp=prng.permutation(ysy)
            nn_p[b]=balanced_accuracy_score(ym,yp[im])-balanced_accuracy_score(yn,yp[ino])
        out["perm_nn"]=nn_p
        if np.isfinite(adv_q):
            for b in range(B_PERM):
                yp=prng.permutation(ys2); pr=predict_table(pcs,yp,P,K)
                q_p[b]=balanced_accuracy_score(_code(ym,lv),pr[pcm])-balanced_accuracy_score(_code(yn,lv),pr[pcn])
            out["perm_q"]=q_p
    return out

rows=[]; perm_nn=[]; perm_q=[]; ident=[]; t0=time.time()
for (ds,spec,mode,rare,tag) in TARGETS:
    br=np.nan
    # identity calibration (synth=train) across seeds
    idn=[]; idq=[]
    for seed in SEEDS:
        r=cell(ds,spec,mode,rare,None,None,seed,identity=True)
        if r: idn.append(r["adv_nn"]); idq.append(r["adv_q"]); br=r["base_rate"]
    im_nn,ilo_nn,ihi_nn=bca(idn); im_q,ilo_q,ihi_q=bca(idq)
    ident.append({"dataset":ds,"spec":spec,"tag":tag,"base_rate":br,
                  "id_nn":im_nn,"id_nn_lo":ilo_nn,"id_nn_hi":ihi_nn,
                  "id_q":im_q,"id_q_lo":ilo_q,"id_q_hi":ihi_q})
    # grid + perms
    for gen in GENS:
        for eps in EPS:
            for seed in SEEDS:
                prng=np.random.default_rng(PERM_SEED+seed*131+abs(hash((ds,spec,gen)))%100000)
                r=cell(ds,spec,mode,rare,gen,eps,seed,want_perm=True,prng=prng)
                if not r: continue
                rows.append({"dataset":ds,"spec":spec,"tag":tag,"mode":mode,"generator":gen,"epsilon":eps,"seed":seed,
                             "adv_nn":r["adv_nn"],"adv_q":r["adv_q"],"base_rate":r["base_rate"],"k_classes":r["k_classes"]})
                if "perm_nn" in r: perm_nn += [{"dataset":ds,"spec":spec,"v":v} for v in r["perm_nn"]]
                if "perm_q" in r: perm_q += [{"dataset":ds,"spec":spec,"v":v} for v in r["perm_q"]]
    print(f"  done {ds}/{spec} ({tag})  base_rate={br:.4f}  ({(time.time()-t0)/60:.1f}m)",flush=True)

res=pd.DataFrame(rows); res.to_csv(OUT/"phase3b_cells.csv",index=False)
idf=pd.DataFrame(ident); idf.to_csv(OUT/"phase3b_identity.csv",index=False)
pnn=pd.DataFrame(perm_nn); pq=pd.DataFrame(perm_q)

# tau per (target, attack)
def tau_of(pdf,ds,spec,q=0.95):
    s=pdf[(pdf.dataset==ds)&(pdf.spec==spec)].v
    return float(np.quantile(s,q)) if len(s) else np.nan
summ=[]
for (ds,spec,mode,rare,tag) in TARGETS:
    s=res[(res.dataset==ds)&(res.spec==spec)]
    if not len(s): continue
    tnn=tau_of(pnn,ds,spec); tq=tau_of(pq,ds,spec)
    mnn,lnn,hnn=bca(s.adv_nn.to_numpy()); mq,lq,hq=bca(s.adv_q.dropna().to_numpy())
    fnn=float(np.mean(s.adv_nn>tnn)) if np.isfinite(tnn) else np.nan
    fq=float(np.mean(s.adv_q.dropna()>tq)) if np.isfinite(tq) else np.nan
    idr=idf[(idf.dataset==ds)&(idf.spec==spec)].iloc[0]
    summ.append({"dataset":ds,"spec":spec,"tag":tag,"base_rate":s.base_rate.iloc[0],
                 "id_nn":idr.id_nn,"id_q":idr.id_q,
                 "tau_nn":tnn,"mean_adv_nn":mnn,"nn_lo":lnn,"nn_hi":hnn,"frac_nn>tau":fnn,"nn_exceed":(mnn>tnn),
                 "tau_q":tq,"mean_adv_q":mq,"q_lo":lq,"q_hi":hq,"frac_q>tau":fq,"q_exceed":(mq>tq)})
S=pd.DataFrame(summ); S.to_csv(OUT/"phase3b_summary.csv",index=False)

def f(x): return f"{x:+.3f}" if isinstance(x,(int,float,np.floating)) and np.isfinite(x) else "  n/a"
print("\n"+"="*126)
print("PHASE 3b — clinical & rare-target leakage (1-NN memorization + Q attribute-only) vs independent permutation-null tau")
print("="*126)
print(f"{'dataset':17s} {'target':15s} {'tag':26s} {'base':>6s} | {'id_nn':>6s} {'tau_nn':>6s} {'adv_nn':>7s} {'nn>t':>5s} | {'id_q':>6s} {'tau_q':>6s} {'adv_q':>7s} {'q>t':>5s}")
for _,r in S.iterrows():
    print(f"{r.dataset:17s} {r.spec:15s} {r.tag:26s} {(f'{r.base_rate:.3f}' if np.isfinite(r.base_rate) else '  -- '):>6s} | "
          f"{f(r.id_nn):>6s} {f(r.tau_nn):>6s} {f(r.mean_adv_nn):>7s} {('Y' if r.nn_exceed else '.'):>5s} | "
          f"{f(r.id_q):>6s} {f(r.tau_q):>6s} {f(r.mean_adv_q):>7s} {('Y' if r.q_exceed else '.'):>5s}")
print("\nwrote phase3b_cells.csv, phase3b_identity.csv, phase3b_summary.csv to",OUT)
