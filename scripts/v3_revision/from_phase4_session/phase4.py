# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase4.py --project-root D:\myproject
"""Phase 4: strengthen the attribute-only (T2) axis — stronger attackers, Q-subset
robustness, per-record tail risk, subtle-leak calibration. Reuses phase2c Q-attack
design, the independent permutation-null tau, identity-release calibration, BCa, and
the partial-record spike. Cached synth only; no retraining of generators.

Attackers on Q (public quasi-identifiers = demographic pool \\ S):
  CM   = conditional-mode (Bayes-optimal under released Q->S)  [phase2c baseline]
  GBM  = HistGradientBoosting on one-hot(Q)                    [stronger, learned]
  LOGIT= calibrated logistic on one-hot(Q)                     [stronger, calibrated]
Advantage = BalAcc(members) - BalAcc(non-members). Each attacker: identity-release
calibration + its OWN pooled permutation-null tau. Writes outputs_v3/phase4/.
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from scipy.stats import norm
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v4" if False else REPO/"outputs_v3"/"phase4"; OUT.mkdir(parents=True,exist_ok=True)
GRID=REPO/"outputs_v2"/"grid"
CAP=5000; AGE_EDGES=[25,35,45,55,65]
GENS=["dp_aim","mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"]
EPS=[0.5,1.0,2.0,3.0,5.0]; SEEDS=[11,22,33]
QI={
 "acs_pums":[("ageband","AGEP"),("ohe","SEX"),("ohe","RAC1P"),("ohe","MAR"),("ohe","NATIVITY")],
 "uci_adult":[("ageband","age"),("ohe","sex"),("ohe","race"),("ohe","native-country"),("ohe","marital-status")],
 "uci_bank_marketing":[("ageband","age"),("ohe","marital"),("ohe","job")],
 "oulad":[("ohe","gender"),("ohe","region"),("ohe","age_band"),("ohe","highest_education")],
 "uci_dropout":[("raw","Gender"),("ageband","Age at enrollment"),("raw","Marital status"),("raw","Nacionality"),("raw","International")],
 "uci_heart_disease":[("ageband","age"),("raw","sex")],
}
SENS={"acs_pums":["DIS"],"uci_adult":["marital-status","sex"],"uci_bank_marketing":["education"],
      "oulad":["disability","imd_band"],"uci_dropout":["Course","Gender","Nacionality"],
      "uci_heart_disease":["cp","sex","thal"]}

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
def label_str(df,spec):
    if spec in df.columns: return df[spec].astype(str).to_numpy()
    cols=[c for c in df.columns if str(c).startswith(spec+"_")]
    if not cols: return None
    idx=df[cols].astype(np.float32).to_numpy().argmax(1)
    return np.array([str(c)[len(spec)+1:] for c in cols])[idx]
def _code(a,v): return np.array([v[x] for x in a],dtype=np.int64)

def build_Q(synth,tr,te,qi):
    """Return profile-strings (for CM) and aligned one-hot matrices (for GBM/LOGIT)."""
    comps={}
    for nm,(k,key) in enumerate(qi):
        cs=comp_str(synth,k,key); cm=comp_str(tr,k,key); cn=comp_str(te,k,key)
        if cs is None or cm is None or cn is None: return None
        comps[f"q{nm}"]=(cs,cm,cn)
    # Map synthetic QI values onto the PUBLIC category schema (train u test). Out-of-
    # schema synthetic values -- a generator fidelity artifact, chiefly dp_ctgan /
    # dp_diffusion emitting continuous relaxations of categorical columns (e.g.
    # Nacionality with ~1585 distinct floats) -- collapse to one sentinel. This is the
    # realistic adversary (it knows the public schema), keeps the attacker consistent
    # across generators, and bounds the one-hot width so GBM/LOGIT stay tractable.
    OTHER="∉"  # the sentinel category for unseen/out-of-schema values
    mapped={}
    for key,(cs,cm,cn) in comps.items():
        css=cs.astype(str); cmm=cm.astype(str); cnn=cn.astype(str)
        pub=pd.unique(np.concatenate([cmm,cnn]))
        css=np.where(np.isin(css,pub),css,OTHER)
        mapped[key]=(css,cmm,cnn,list(pub)+[OTHER])
    # profile strings (built from the schema-mapped components)
    prof_s=np.array(["|".join(mapped[k][0][i] for k in mapped) for i in range(len(synth))])
    prof_m=np.array(["|".join(mapped[k][1][i] for k in mapped) for i in range(len(tr))])
    prof_n=np.array(["|".join(mapped[k][2][i] for k in mapped) for i in range(len(te))])
    # one-hot aligned, fixed to the public category set (+ sentinel)
    frames=[]
    for key,(css,cmm,cnn,cats) in mapped.items():
        allv=pd.Categorical(np.concatenate([css,cmm,cnn]),categories=cats)
        d=pd.get_dummies(allv,prefix=key)
        frames.append(d.to_numpy(np.float32))
    X=np.hstack(frames); ns=len(synth); nm=len(tr)
    return prof_s,prof_m,prof_n,X[:ns],X[ns:ns+nm],X[ns+nm:]

# ---- attackers: return (bal_mem,bal_non,adv, pred_mem, pred_non) on integer label space ----
def cm_fit_predict(prof_s,ys,prof_m,prof_n,lv,pv):
    P=len(pv); K=len(lv)
    M=np.zeros((P,K),dtype=np.int64); np.add.at(M,(_code(prof_s,pv),ys),1)
    g=int(np.bincount(ys,minlength=K).argmax()); tab=np.full(P,g,dtype=np.int64); seen=M.sum(1)>0; tab[seen]=M[seen].argmax(1)
    return tab[_code(prof_m,pv)],tab[_code(prof_n,pv)]
def gbm_fit_predict(Xs,ys,Xm,Xn,seed):
    clf=HistGradientBoostingClassifier(max_iter=25,learning_rate=0.25,max_leaf_nodes=8,
                                       min_samples_leaf=50,random_state=seed)
    clf.fit(Xs,ys); return clf.predict(Xm),clf.predict(Xn),clf
def logit_fit_predict(Xs,ys,Xm,Xn,seed,calibrate=False):
    cnts=np.bincount(ys); base=LogisticRegression(max_iter=300,C=1.0)
    if calibrate and cnts.min()>=3 and len(cnts)>=2:
        try:
            clf=CalibratedClassifierCV(base,method="sigmoid",cv=3); clf.fit(Xs,ys)
        except Exception:
            clf=base.fit(Xs,ys)
    else:
        clf=base.fit(Xs,ys)
    return clf.predict(Xm),clf.predict(Xn),clf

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
def bca(a,nb=4000,s=20260819):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; n=len(x)
    if n<2: return (float(x.mean()) if n else np.nan,np.nan,np.nan)
    th=float(x.mean()); b=x[np.random.default_rng(s).integers(0,n,size=(nb,n))].mean(1)
    p=min(max(np.mean(b<th),1/(nb+1)),1-1/(nb+1)); z0=norm.ppf(p)
    jk=(x.sum()-x)/(n-1); jb=jk.mean(); den=6*(np.sum((jb-jk)**2)**1.5); ac=(np.sum((jb-jk)**3)/den) if den else 0
    f=lambda z: norm.cdf(z0+(z0+z)/(1-ac*(z0+z)))
    return th,float(np.percentile(b,100*f(norm.ppf(.025)))),float(np.percentile(b,100*f(norm.ppf(.975))))

def load_cell(ds,spec,gen,eps,seed,qi,identity=False):
    tr,te=splits(ds,seed)
    if identity: synth=tr.copy()
    else:
        sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
        if not sp.exists(): return None
        synth=read_syn(sp)
    ss=label_str(synth,spec); sm=label_str(tr,spec); sn=label_str(te,spec)
    if ss is None or sm is None or sn is None: return None
    # Public CLASS schema for the sensitive attribute (known to the adversary) = classes
    # present in real train u test. Synthetic rows whose label is out-of-schema -- again a
    # generator fidelity artifact (dp_diffusion / dp_ctgan emit e.g. Gender as thousands of
    # distinct floats) -- carry no usable supervision, so drop them. This keeps K bounded so
    # GBM/LOGIT stay tractable, and is a no-op whenever synth labels are already in-schema.
    lv={v:i for i,v in enumerate(pd.unique(np.concatenate([sm,sn])))}
    keep=np.isin(ss,list(lv))
    if keep.sum()<2 or len(np.unique(ss[keep]))<2: return None
    b=build_Q(synth,tr,te,qi)
    if b is None: return None
    prof_s,prof_m,prof_n,Xs,Xm,Xn=b
    ss=ss[keep]; prof_s=prof_s[keep]; Xs=Xs[keep]   # keep synth-aligned arrays in step
    pv={v:i for i,v in enumerate(pd.unique(np.concatenate([prof_s,prof_m,prof_n])))}
    ys=_code(ss,lv); ym=_code(sm,lv); yn=_code(sn,lv)
    return dict(ys=ys,ym=ym,yn=yn,prof_s=prof_s,prof_m=prof_m,prof_n=prof_n,Xs=Xs,Xm=Xm,Xn=Xn,lv=lv,pv=pv)

def run_attacker(name,c,seed,want_pred=False):
    if name=="CM": pm,pn=cm_fit_predict(c["prof_s"],c["ys"],c["prof_m"],c["prof_n"],c["lv"],c["pv"])
    elif name=="GBM": pm,pn,_=gbm_fit_predict(c["Xs"],c["ys"],c["Xm"],c["Xn"],seed)
    else: pm,pn,_=logit_fit_predict(c["Xs"],c["ys"],c["Xm"],c["Xn"],seed)
    bm=balanced_accuracy_score(c["ym"],pm); bn=balanced_accuracy_score(c["yn"],pn)
    if want_pred: return bm,bn,bm-bn,pm,pn
    return bm,bn,bm-bn
def null_adv(name,c,seed,yperm):
    cc=dict(c); cc["ys"]=yperm
    return run_attacker(name,cc,seed)[2]   # advantage scalar only (not the bm,bn,adv tuple)

if "--smoke" in sys.argv:
    c=load_cell("acs_pums","DIS","dp_aim",1.0,11,q_for("acs_pums","DIS"))
    for nm in ["CM","GBM","LOGIT"]:
        t0=time.time()
        for _ in range(5): bm,bn,adv=run_attacker(nm,c,11)
        print(f"  {nm}: bm={bm:.3f} bn={bn:.3f} adv={adv:+.4f}  ({(time.time()-t0)/5*1000:.0f}ms/fit)")
    print("smoke ok"); sys.exit(0)

ATTACKERS=["CM","GBM","LOGIT"]
B_NULL={"CM":40,"GBM":6,"LOGIT":20}  # computed on seed==SEEDS[0] cells only, pooled
PERM_SEED=20260819

# ============================ PART 1 ============================
print("="*110); print("PART 1: stronger attribute-only attackers vs own independent permutation-null tau"); print("="*110,flush=True)
cells=[]; nulls={a:[] for a in ATTACKERS}; ident={a:[] for a in ATTACKERS}; t0=time.time(); nc=0
for ds in SENS:
    for spec in SENS[ds]:
        qi=q_for(ds,spec)
        # identity calibration per attacker (synth=train), across seeds
        idv={a:[] for a in ATTACKERS}
        for seed in SEEDS:
            ci=load_cell(ds,spec,None,None,seed,qi,identity=True)
            if ci is None: continue
            for a in ATTACKERS:
                try: idv[a].append(run_attacker(a,ci,seed)[2])
                except Exception: pass
        for a in ATTACKERS:
            m,lo,hi=bca(idv[a]); ident[a].append({"dataset":ds,"spec":spec,"id_mean":m,"id_lo":lo,"id_hi":hi})
        # grid
        for gen in GENS:
            for eps in EPS:
                for seed in SEEDS:
                    c=load_cell(ds,spec,gen,eps,seed,qi)
                    if c is None: continue
                    row={"dataset":ds,"spec":spec,"generator":gen,"epsilon":eps,"seed":seed}
                    prng=np.random.default_rng(PERM_SEED+seed*131+abs(hash((ds,spec,gen)))%100000)
                    for a in ATTACKERS:
                        try:
                            bm,bn,adv=run_attacker(a,c,seed); row[f"adv_{a}"]=adv
                            if seed==SEEDS[0]:
                                for b in range(B_NULL[a]):
                                    nulls[a].append(null_adv(a,c,seed,prng.permutation(c["ys"])))
                        except Exception as e:
                            row[f"adv_{a}"]=np.nan
                    cells.append(row); nc+=1
                    if nc%60==0: print(f"  part1 {nc} cells ({(time.time()-t0)/60:.1f}m)",flush=True)
res=pd.DataFrame(cells); res.to_csv(OUT/"part1_cells.csv",index=False)
idf={a:pd.DataFrame(ident[a]) for a in ATTACKERS}
tau={a:(float(np.quantile(nulls[a],0.95)),float(np.quantile(nulls[a],0.99)),len(nulls[a])) for a in ATTACKERS}
p1=[]
for a in ATTACKERS:
    s=res[f"adv_{a}"].dropna(); m,lo,hi=bca(s.to_numpy())
    t05,t01,nn=tau[a]
    g=res.groupby(["dataset","spec"])[f"adv_{a}"].mean()
    ex05=int((g>t05).sum()); ex01=int((g>t01).sum())
    idm=idf[a].id_mean.mean()
    p1.append({"attacker":a,"identity_mean_adv":idm,"tau05":t05,"tau01":t01,"null_n":nn,
               "grid_mean_adv":m,"bca_lo":lo,"bca_hi":hi,"n_configs":len(g),
               "configs>tau05":ex05,"configs>tau01":ex01})
P1=pd.DataFrame(p1); P1.to_csv(OUT/"part1_attacker_summary.csv",index=False)
for a in ATTACKERS: idf[a].to_csv(OUT/f"part1_identity_{a}.csv",index=False)
print("\nPER-ATTACKER SUMMARY:")
print(f"{'attacker':7s} {'id_adv':>7s} {'tau05':>7s} {'tau01':>7s} {'grid_mean':>10s} {'BCa95':>20s} {'>t05':>5s} {'>t01':>5s}")
for _,r in P1.iterrows():
    print(f"{r.attacker:7s} {r.identity_mean_adv:>+7.3f} {r.tau05:>+7.3f} {r.tau01:>+7.3f} {r.grid_mean_adv:>+10.4f} [{r.bca_lo:+.4f},{r.bca_hi:+.4f}] {int(r['configs>tau05']):>5d} {int(r['configs>tau01']):>5d}")
print(f"  (n_configs per attacker = {P1.n_configs.iloc[0]})")
np.save(OUT/"_tau.npy",tau,allow_pickle=True)

print("\nPART 1 done ({:.1f}m). (parts 2-4 continue in phase4b.py)".format((time.time()-t0)/60),flush=True)
