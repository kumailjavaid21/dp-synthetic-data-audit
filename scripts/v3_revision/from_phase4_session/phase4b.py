# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase4b.py --project-root D:\myproject
"""Phase 4 parts 2-4: QI-subset sensitivity, per-record tail risk, subtle-leak floor.
Uses the SAME attacker definition as phase4.py Part 1: quasi-identifiers encoded onto
the public category schema (train u test), the sensitive attribute restricted to its
public class schema (out-of-schema synthetic rows dropped), conditional-mode / GBM /
logistic attackers. Reads part1 tau from outputs_v3/phase4/_tau.npy. Cached synth only;
no retraining. Writes outputs_v3/phase4/.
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
from scipy.stats import norm
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v3"/"phase4"; GRID=REPO/"outputs_v2"/"grid"
CAP=5000; AGE_EDGES=[25,35,45,55,65]
GENS=["dp_aim","mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"]; EPS=[0.5,1.0,2.0,3.0,5.0]; SEEDS=[11,22,33]
QI={
 "acs_pums":[("ageband","AGEP"),("ohe","SEX"),("ohe","RAC1P"),("ohe","MAR"),("ohe","NATIVITY")],
 "uci_adult":[("ageband","age"),("ohe","sex"),("ohe","race"),("ohe","native-country"),("ohe","marital-status")],
 "uci_bank_marketing":[("ageband","age"),("ohe","marital"),("ohe","job")],
 "oulad":[("ohe","gender"),("ohe","region"),("ohe","age_band"),("ohe","highest_education")],
}
LARGE_SENS={"acs_pums":["DIS"],"uci_adult":["marital-status","sex"],"uci_bank_marketing":["education"],
            "oulad":["disability","imd_band"]}
OTHER="\u2209"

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
def comps_of(df,qi):
    out=[]
    for (k,key) in qi:
        c=comp_str(df,k,key)
        if c is None: return None
        out.append(c)
    return out  # list of arrays

def syn_prep(comp_syn,S_syn,comp_mem,comp_non,S_mem,S_non):
    """Build attacker inputs with the SAME public-schema handling as phase4.py:
    Q mapped onto public categories (train u test; out-of-schema synth -> sentinel),
    sensitive attr restricted to public classes (out-of-schema synth ROWS dropped).
    Returns None if <2 in-schema synth classes remain. comp_* are lists of str arrays."""
    nq=len(comp_syn)
    css=[];cmm=[];cnn=[];cats=[]
    for j in range(nq):
        a=comp_syn[j].astype(str); b=comp_mem[j].astype(str); c=comp_non[j].astype(str)
        pub=pd.unique(np.concatenate([b,c]))
        css.append(np.where(np.isin(a,pub),a,OTHER)); cmm.append(b); cnn.append(c); cats.append(list(pub)+[OTHER])
    ns=len(S_syn); nm=len(S_mem); nn=len(S_non)
    prof_s=np.array(["|".join(css[j][i] for j in range(nq)) for i in range(ns)])
    prof_m=np.array(["|".join(cmm[j][i] for j in range(nq)) for i in range(nm)])
    prof_n=np.array(["|".join(cnn[j][i] for j in range(nq)) for i in range(nn)])
    frames=[]
    for j in range(nq):
        allv=pd.Categorical(np.concatenate([css[j],cmm[j],cnn[j]]),categories=cats[j])
        frames.append(pd.get_dummies(allv,prefix=f"q{j}").to_numpy(np.float32))
    X=np.hstack(frames); Xs,Xm,Xn=X[:ns],X[ns:ns+nm],X[ns+nm:]
    ss=S_syn.astype(str); sm=S_mem.astype(str); sn=S_non.astype(str)
    lv={v:i for i,v in enumerate(pd.unique(np.concatenate([sm,sn])))}
    keep=np.isin(ss,list(lv))
    if keep.sum()<2 or len(np.unique(ss[keep]))<2: return None
    ss=ss[keep]; prof_s=prof_s[keep]; Xs=Xs[keep]
    pv={v:i for i,v in enumerate(pd.unique(np.concatenate([prof_s,prof_m,prof_n])))}
    return dict(prof_s=prof_s,prof_m=prof_m,prof_n=prof_n,Xs=Xs,Xm=Xm,Xn=Xn,
                ys=_code(ss,lv),ym=_code(sm,lv),yn=_code(sn,lv),lv=lv,pv=pv)

def cm_pred(prof_s,ys,prof_m,prof_n,lv,pv):
    P=len(pv);K=len(lv); M=np.zeros((P,K),dtype=np.int64); np.add.at(M,(_code(prof_s,pv),ys),1)
    g=int(np.bincount(ys,minlength=K).argmax()); tab=np.full(P,g,dtype=np.int64); seen=M.sum(1)>0; tab[seen]=M[seen].argmax(1)
    return tab[_code(prof_m,pv)],tab[_code(prof_n,pv)]
def gbm_pred(Xs,ys,Xm,Xn,seed):
    clf=HistGradientBoostingClassifier(max_iter=25,learning_rate=0.25,max_leaf_nodes=8,
                                       min_samples_leaf=50,early_stopping=False,random_state=seed).fit(Xs,ys)
    return clf.predict(Xm),clf.predict(Xn)
def logit_pred(Xs,ys,Xm,Xn,seed):
    clf=LogisticRegression(max_iter=300,C=1.0).fit(Xs,ys); return clf.predict(Xm),clf.predict(Xn)

_cache={}; _syn={}
def splits(ds,seed):
    if ds not in _cache:
        o=get_dataset(ds); _cache[ds]=(o.load_train(),o.load_test())
    tr,te=_cache[ds]; n=min(CAP,len(tr),len(te))
    return (tr.sample(n=n,random_state=seed).reset_index(drop=True),te.sample(n=n,random_state=seed).reset_index(drop=True))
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

tau=np.load(OUT/"_tau.npy",allow_pickle=True).item()  # {attacker:(t05,t01,n)}
def adv_of(d,seed):
    out={}
    pm,pn=cm_pred(d["prof_s"],d["ys"],d["prof_m"],d["prof_n"],d["lv"],d["pv"]); out["CM"]=balanced_accuracy_score(d["ym"],pm)-balanced_accuracy_score(d["yn"],pn)
    pm,pn=gbm_pred(d["Xs"],d["ys"],d["Xm"],d["Xn"],seed); out["GBM"]=balanced_accuracy_score(d["ym"],pm)-balanced_accuracy_score(d["yn"],pn)
    pm,pn=logit_pred(d["Xs"],d["ys"],d["Xm"],d["Xn"],seed); out["LOGIT"]=balanced_accuracy_score(d["ym"],pm)-balanced_accuracy_score(d["yn"],pn)
    return out

# ============================ PART 2: QI-subset sensitivity ============================
print("="*110); print("PART 2: QI-subset sensitivity (minimal / medium / maximal Q)"); print("="*110,flush=True)
def subsets(qi):
    n=len(qi); return {"minimal":qi[:min(2,n)],"medium":qi[:min(3,n)],"maximal":qi}
rows2=[]; t0=time.time()
for ds in LARGE_SENS:
    for spec in LARGE_SENS[ds]:
        full=q_for(ds,spec)
        for sub_name,qsub in subsets(full).items():
            if not qsub: continue
            idv={a:[] for a in ["CM","GBM","LOGIT"]}; grid={a:[] for a in ["CM","GBM","LOGIT"]}
            for seed in SEEDS:
                tr,te=splits(ds,seed)
                cm=comps_of(tr,qsub); cn=comps_of(te,qsub); sm=label_str(tr,spec); sn=label_str(te,spec)
                if None in (cm,cn) or sm is None: continue
                di=syn_prep(cm,sm,cm,cn,sm,sn)            # identity (synth=train)
                if di is not None:
                    a=adv_of(di,seed)
                    for k in a: idv[k].append(a[k])
                for gen in GENS:
                    for eps in EPS:
                        sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
                        if not sp.exists(): continue
                        synth=read_syn(sp); cS=comps_of(synth,qsub); sS=label_str(synth,spec)
                        if cS is None or sS is None: continue
                        d=syn_prep(cS,sS,cm,cn,sm,sn)
                        if d is None: continue
                        a=adv_of(d,seed)
                        for k in a: grid[k].append(a[k])
            for atk in ["CM","GBM","LOGIT"]:
                idm,_,_=bca(idv[atk]); gm,glo,ghi=bca(grid[atk]); t05=tau[atk][0]
                rows2.append({"dataset":ds,"spec":spec,"Q_subset":sub_name,"n_QI":len(qsub),"attacker":atk,
                              "identity_adv":idm,"grid_mean_adv":gm,"grid_lo":glo,"grid_hi":ghi,
                              "tau05":t05,"grid>tau05":(gm>t05)})
        print(f"  part2 done {ds}/{spec} ({(time.time()-t0)/60:.1f}m)",flush=True)
R2=pd.DataFrame(rows2); R2.to_csv(OUT/"part2_qi_sensitivity.csv",index=False)
print("\nQI-subset sensitivity (identity grows with |Q|; grid advantage stays ~0 < tau):")
print(f"{'dataset':17s} {'spec':14s} {'subset':8s} {'nQI':>3s} {'attacker':7s} {'id_adv':>7s} {'grid_adv':>8s} {'tau05':>6s} {'>t05':>4s}")
for _,r in R2.iterrows():
    print(f"{r.dataset:17s} {r.spec:14s} {r.Q_subset:8s} {int(r.n_QI):>3d} {r.attacker:7s} {r.identity_adv:>+7.3f} {r.grid_mean_adv:>+8.4f} {r.tau05:>+6.3f} {('Y' if r['grid>tau05'] else '.'):>4s}")

# ============================ PART 3: per-record tail risk ============================
print("\n"+"="*110); print("PART 3: per-record tail risk (attribute-only). a_i = correct(member i) - acc(matched-profile non-members)"); print("="*110,flush=True)
def per_record_a(d,kind,ys_override=None,seed=0):
    ys=d["ys"] if ys_override is None else ys_override
    if kind=="CM": pm,pn=cm_pred(d["prof_s"],ys,d["prof_m"],d["prof_n"],d["lv"],d["pv"])
    else: pm,pn=gbm_pred(d["Xs"],ys,d["Xm"],d["Xn"],seed)
    corr_m=(pm==d["ym"]).astype(float); corr_n=(pn==d["yn"]).astype(float)
    from collections import defaultdict
    acc=defaultdict(list)
    for p,cc in zip(d["prof_n"],corr_n): acc[p].append(cc)
    gmean=corr_n.mean(); pacc={k:np.mean(v) for k,v in acc.items()}
    base=np.array([pacc.get(p,gmean) for p in d["prof_m"]])
    return corr_m-base
t0=time.time(); A={"CM":[],"GBM":[]}; Anull={"CM":[]}
for ds in LARGE_SENS:
    for spec in LARGE_SENS[ds]:
        qi=q_for(ds,spec)
        for seed in [11]:
            tr,te=splits(ds,seed)
            cm_=comps_of(tr,qi); cn_=comps_of(te,qi); sm=label_str(tr,spec); sn=label_str(te,spec)
            for gen in GENS:
                for eps in EPS:
                    sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
                    if not sp.exists(): continue
                    synth=read_syn(sp); cS=comps_of(synth,qi); sS=label_str(synth,spec)
                    if cS is None or sS is None: continue
                    d=syn_prep(cS,sS,cm_,cn_,sm,sn)
                    if d is None: continue
                    A["CM"].append(per_record_a(d,"CM"))
                    A["GBM"].append(per_record_a(d,"GBM",seed=seed))
                    prng=np.random.default_rng(777+abs(hash((ds,spec,gen)))%99999)
                    Anull["CM"].append(per_record_a(d,"CM",ys_override=prng.permutation(d["ys"])))
    print(f"  part3 done {ds} ({(time.time()-t0)/60:.1f}m)",flush=True)
rows3=[]
null=np.concatenate(Anull["CM"]) if Anull["CM"] else np.array([])
t05=float(np.quantile(null,0.95)); t01=float(np.quantile(null,0.99))
for atk in ["CM","GBM"]:
    a=np.concatenate(A[atk]) if A[atk] else np.array([])
    p95=float(np.quantile(a,0.95)); p99=float(np.quantile(a,0.99)); mx=float(a.max())
    out05=float(np.mean(a>t05)); out01=float(np.mean(a>t01))
    rows3.append({"attacker":atk,"n_records":len(a),"record_p95":p95,"record_p99":p99,"record_max":mx,
                  "null_tau05":t05,"null_tau01":t01,"frac_records>tau05":out05,"frac_records>tau01":out01})
R3=pd.DataFrame(rows3); R3.to_csv(OUT/"part3_per_record_tail.csv",index=False)
print("\nPer-record upper-tail advantage vs per-record permutation-null tau (CM null as reference):")
print(f"{'attacker':7s} {'n_rec':>8s} {'p95':>7s} {'p99':>7s} {'max':>7s} {'nullt05':>8s} {'nullt01':>8s} {'frac>t05':>9s} {'frac>t01':>9s}")
for _,r in R3.iterrows():
    print(f"{r.attacker:7s} {int(r.n_records):>8d} {r.record_p95:>+7.3f} {r.record_p99:>+7.3f} {r.record_max:>+7.3f} {r.null_tau05:>+8.3f} {r.null_tau01:>+8.3f} {r['frac_records>tau05']:>9.4f} {r['frac_records>tau01']:>9.4f}")

# ============================ PART 4: subtle-leak detection floor (partial-record spikes) ============================
print("\n"+"="*110); print("PART 4: partial-record (attribute-only) spike detection floor per attacker"); print("="*110,flush=True)
SPIKE=[("acs_pums","DIS"),("uci_adult","marital-status")]; FRACS=[0.0,0.005,0.01,0.02,0.05,0.1,0.25]; SP_SEEDS=[11,22,33]; BASE_GEN="dp_aim"; SP_EPS=3.0
def spiked_adv(ds,spec,seed,frac):
    qi=q_for(ds,spec); tr,te=splits(ds,seed)
    sp=GRID/ds/BASE_GEN/f"eps{SP_EPS}"/f"seed{seed}"/"synth.csv"
    if not sp.exists(): return None
    synth=read_syn(sp)
    cS=comps_of(synth,qi); sS=label_str(synth,spec); cm_=comps_of(tr,qi); cn_=comps_of(te,qi); sm=label_str(tr,spec); sn=label_str(te,spec)
    if cS is None or sS is None: return None
    N=min(CAP,len(sS),len(tr)); nleak=int(round(frac*N)); nbase=N-nleak
    rng=np.random.default_rng(seed*7+13)
    bidx=rng.choice(len(sS),size=min(nbase,len(sS)),replace=len(sS)<nbase)
    midx=rng.choice(len(sm),size=nleak,replace=len(sm)<nleak) if nleak>0 else np.array([],dtype=int)
    comp_sp=[np.concatenate([cS[j][bidx],(cm_[j][midx] if nleak>0 else cm_[j][:0])]) for j in range(len(qi))]
    S_sp=np.concatenate([sS[bidx],(sm[midx] if nleak>0 else sm[:0])])
    d=syn_prep(comp_sp,S_sp,cm_,cn_,sm,sn)
    if d is None: return None
    return adv_of(d,seed)
rows4=[]; t0=time.time()
for ds,spec in SPIKE:
    data={a:{f:[] for f in FRACS} for a in ["CM","GBM","LOGIT"]}
    for seed in SP_SEEDS:
        for f in FRACS:
            r=spiked_adv(ds,spec,seed,f)
            if r is None: continue
            for a in r: data[a][f].append(r[a])
    for atk in ["CM","GBM","LOGIT"]:
        inc={f:[] for f in FRACS}
        for i,seed in enumerate(SP_SEEDS):
            b=data[atk][0.0][i] if i<len(data[atk][0.0]) else None
            for f in FRACS:
                if i<len(data[atk][f]) and b is not None: inc[f].append(data[atk][f][i]-b)
        floor=None
        for f in FRACS:
            if f==0: continue
            m,lo,hi=bca(inc[f])
            rows4.append({"dataset":ds,"spec":spec,"attacker":atk,"frac":f,"inc_mean":m,"inc_lo":lo,"inc_hi":hi,"sig":(lo>0)})
            if lo>0 and floor is None: floor=f
        rows4.append({"dataset":ds,"spec":spec,"attacker":atk,"frac":"FLOOR","inc_mean":floor})
    print(f"  part4 done {ds}/{spec} ({(time.time()-t0)/60:.1f}m)",flush=True)
R4=pd.DataFrame(rows4); R4.to_csv(OUT/"part4_spike_floor.csv",index=False)
print("\nPartial-record spike detection floor (smallest frac with paired-increment BCa lo>0):")
for ds,spec in SPIKE:
    print(f"  {ds}/{spec}:")
    for atk in ["CM","GBM","LOGIT"]:
        fl=R4[(R4.dataset==ds)&(R4.spec==spec)&(R4.attacker==atk)&(R4.frac=="FLOOR")].inc_mean.iloc[0]
        row=R4[(R4.dataset==ds)&(R4.spec==spec)&(R4.attacker==atk)&(R4.frac!="FLOOR")]
        prog=" ".join(f"{fr}:{m:+.3f}{'*' if s else ''}" for fr,m,s in zip(row.frac,row.inc_mean,row.sig))
        print(f"    {atk:6s} floor={fl}   [{prog}]")
print("\nwrote part2_qi_sensitivity.csv, part3_per_record_tail.csv, part4_spike_floor.csv to",OUT,flush=True)
