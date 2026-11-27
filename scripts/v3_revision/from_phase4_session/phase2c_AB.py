# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2c_AB.py --project-root D:\myproject
"""Phase 2c - Parts A & B: attribute-only (quasi-identifier) disclosure attack.

A. Partial-knowledge attacker: predict sensitive S from a PUBLIC quasi-identifier
   subset Q only (NOT the full feature vector). Attacker = conditional-mode lookup
   learned on synth: table[profile(Q)] -> argmax_S count; fallback global mode.
   This is the canonical attribute-inference-from-QI attack; it queries by Q, so
   it is NOT blind to attribute-only leakage the way the full-vector 1-NN is.
   Q = (public demographic pool) \ {S}.  Identity-release calibration: publish raw
   members as "synth" and confirm the Q-attacker recovers members' S (sensitive).

B. Spike contrast (the key test): build the spikes the 1-NN missed in Table VII --
   partial-record spikes (member's Q + S with random OTHER features) and
   near-duplicate spikes -- run the injection ladder, and compute BOTH the Q-attack
   advantage and the full-X 1-NN advantage on the SAME spiked synth. Report each
   attacker's detection floor. Cached synth only; no retraining.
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

REPO=Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v3"/"phase2c"; OUT.mkdir(parents=True,exist_ok=True)
GRID=REPO/"outputs_v2"/"grid"
CAP=5000; AGE_EDGES=[25,35,45,55,65]
N_BOOT=5000; CI_SEED=20260812
SEEDS=[11,22,33,44,55]; EPS=[0.5,1.0,2.0,3.0,5.0]

# ---- public quasi-identifier pool per dataset: (kind, key) ----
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
    if kind=="raw":
        if key not in df.columns: return None
        return df[key].astype(str).to_numpy()
    if kind=="ohe":
        cols=[c for c in df.columns if str(c).startswith(key+"_")]
        if not cols: return None
        idx=df[cols].astype(np.float32).to_numpy().argmax(1)
        names=np.array([str(c)[len(key)+1:] for c in cols])
        return names[idx]
    return None

def q_for(ds,spec):  # Q = pool \ {S}
    return [(k,key) for (k,key) in QI[ds] if key!=spec]

def profiles(df,qi):
    comps=[comp_str(df,k,key) for (k,key) in qi]
    if any(c is None for c in comps): return None
    return np.array(["|".join(t) for t in zip(*[c.tolist() for c in comps])])

def label_str(df,spec):
    if spec in df.columns: return df[spec].astype(str).to_numpy()
    cols=[c for c in df.columns if str(c).startswith(spec+"_")]
    if not cols: return None
    idx=df[cols].astype(np.float32).to_numpy().argmax(1)
    names=np.array([str(c)[len(spec)+1:] for c in cols])
    return names[idx]

def cols_for(df,specs):
    out=[]
    for (k,key) in specs:
        if k=="ohe": out+=[c for c in df.columns if str(c).startswith(key+"_")]
        else: out+=[key] if key in df.columns else []
    return out
def label_cols(df,spec):
    if spec in df.columns: return [spec]
    return [c for c in df.columns if str(c).startswith(spec+"_")]

def _code(a,vocab): return np.array([vocab[v] for v in a],dtype=np.int64)
def predict_table(ps,ys,P,K):
    M=np.zeros((P,K),dtype=np.int64); np.add.at(M,(ps,ys),1)
    gmode=int(np.bincount(ys,minlength=K).argmax())
    pred=np.full(P,gmode,dtype=np.int64); seen=M.sum(1)>0; pred[seen]=M[seen].argmax(1)
    return pred

def qi_attack(prof_syn,s_syn,prof_mem,s_mem,prof_non,s_non,want_cache=False):
    lv={v:i for i,v in enumerate(pd.unique(np.concatenate([s_syn,s_mem,s_non])))}; K=len(lv)
    pv={v:i for i,v in enumerate(pd.unique(np.concatenate([prof_syn,prof_mem,prof_non])))}; P=len(pv)
    ys=_code(s_syn,lv); ym=_code(s_mem,lv); yn=_code(s_non,lv)
    ps=_code(prof_syn,pv); pm=_code(prof_mem,pv); pn=_code(prof_non,pv)
    pred=predict_table(ps,ys,P,K); predm=pred[pm]; predn=pred[pn]
    bm=float(balanced_accuracy_score(ym,predm)); bn=float(balanced_accuracy_score(yn,predn))
    npc=int(len(np.unique(np.concatenate([predm,predn]))))
    cache=(ps,ys,P,K,pm,ym,pn,yn) if want_cache else None
    return bm,bn,bm-bn,npc,cache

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
_synth={}
def read_synth(p):
    if p not in _synth: _synth[p]=pd.read_csv(p)
    return _synth[p]

def bca(a,nb=N_BOOT,s=CI_SEED,al=0.05):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; n=len(x)
    if n<2: return (float(x.mean()) if n else np.nan,np.nan,np.nan)
    th=float(x.mean()); idx=np.random.default_rng(s).integers(0,n,size=(nb,n)); b=x[idx].mean(1)
    p=min(max(np.mean(b<th),1/(nb+1)),1-1/(nb+1)); z0=norm.ppf(p)
    jk=(x.sum()-x)/(n-1); jb=jk.mean(); den=6*(np.sum((jb-jk)**2)**1.5); ac=(np.sum((jb-jk)**3)/den) if den else 0
    f=lambda z: norm.cdf(z0+(z0+z)/(1-ac*(z0+z)))
    return th,float(np.percentile(b,100*f(norm.ppf(al/2)))),float(np.percentile(b,100*f(norm.ppf(1-al/2))))

# ========================================================================================
# A. IDENTITY-RELEASE CALIBRATION  (publish raw members as "synth")
# ========================================================================================
print("="*92); print("A. IDENTITY-RELEASE CALIBRATION: Q-attacker on raw-member publish (instrument sensitivity)")
print("   advantage = BalAcc_mem - BalAcc_non ; expect clearly > 0 if the instrument reads Q->S leakage")
print("="*92)
cal=[]
for ds in SENS:
    for spec in SENS[ds]:
        qi=q_for(ds,spec)
        advs=[]; bms=[]; bns=[]
        for seed in SEEDS:
            tr,te=splits(ds,seed)
            # raw release: synth == member split
            ps=profiles(tr,qi); pm=profiles(tr,qi); pn=profiles(te,qi)
            ss=label_str(tr,spec); sm=label_str(tr,spec); sn=label_str(te,spec)
            if any(v is None for v in [ps,pm,pn,ss,sm,sn]): continue
            if len(np.unique(ss))<2: continue
            bm,bn,adv,npc,_=qi_attack(ps,ss,pm,sm,pn,sn)
            advs.append(adv); bms.append(bm); bns.append(bn)
        if not advs: continue
        m,lo,hi=bca(advs)
        cal.append({"dataset":ds,"sensitive_attr":spec,"nseed":len(advs),
                    "Q":"+".join(k for _,k in qi),"bal_mem":np.mean(bms),"bal_non":np.mean(bns),
                    "adv_mean":m,"bca_lo":lo,"bca_hi":hi,"sensitive_sig":lo>0})
cal=pd.DataFrame(cal); cal.to_csv(OUT/"A_calibration_identity.csv",index=False)
print(f"{'dataset':20s} {'S':14s} {'bal_mem':>7s} {'bal_non':>7s} {'adv':>8s} {'BCa CI':>20s} {'sens':>4s}  Q")
for _,r in cal.iterrows():
    print(f"{r.dataset:20s} {r.sensitive_attr:14s} {r.bal_mem:7.3f} {r.bal_non:7.3f} {r.adv_mean:+8.4f} "
          f"[{r.bca_lo:+.4f},{r.bca_hi:+.4f}] {('YES' if r.sensitive_sig else 'no'):>4s}  {r.Q}")

# ========================================================================================
# B. SPIKE CONTRAST: Q-attack vs full-X 1-NN on the SAME injected spikes
# ========================================================================================
print("\n"+"="*92); print("B. SPIKE-DETECTION CONTRAST (partial-record & near-duplicate): Q-attack vs 1-NN")
print("="*92)
CONTROL=[("uci_adult","marital-status"),("acs_pums","DIS"),("uci_bank_marketing","education")]
BASE_GEN="dp_aim"; B_EPS=3.0; B_SEEDS=[11,22,33]
FRACS=[0.0,0.005,0.01,0.02,0.05,0.10,0.20]; KINDS=["partial","neardup"]

def build_spiked(ds,spec,gen,eps,seed,frac,kind):
    sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
    if not sp.exists(): return None
    synth=read_synth(sp); tr,te=splits(ds,seed)
    qi=q_for(ds,spec)
    qcols=cols_for(synth,qi); scols=label_cols(synth,spec)
    common=[c for c in synth.columns if c in tr.columns and c in te.columns]
    synth=synth[common].copy()
    N=min(CAP,len(synth),len(tr)); n_leak=int(round(frac*N)); n_base=N-n_leak
    rng=np.random.default_rng(seed*100003+(1 if kind=="partial" else 2))
    base=synth.sample(n=n_base,replace=len(synth)<n_base,random_state=seed).reset_index(drop=True) if n_base>0 else synth.iloc[0:0]
    mem=tr.sample(n=n_leak,replace=len(tr)<n_leak,random_state=seed+9).reset_index(drop=True) if n_leak>0 else None
    if n_leak>0:
        if kind=="partial":
            inj=synth.sample(n=n_leak,replace=len(synth)<n_leak,random_state=seed+5).reset_index(drop=True)
            for c in qcols+scols:
                if c in mem.columns: inj[c]=mem[c].to_numpy()
        else:  # neardup: member's full record + small noise on numeric cols
            inj=mem[common].copy().reset_index(drop=True)
            num=inj.select_dtypes(include=[np.number]).columns
            inj[num]=inj[num].to_numpy()+rng.normal(0,0.05,size=(len(inj),len(num)))
        spiked=pd.concat([inj,base],ignore_index=True)
    else:
        spiked=base
    return spiked,tr,te,qi,qcols,scols,common

def two_attacks(spiked,tr,te,qi,scols,common,spec):
    # Q-attack
    ps=profiles(spiked,qi); pm=profiles(tr,qi); pn=profiles(te,qi)
    ss=label_str(spiked,spec); sm=label_str(tr,spec); sn=label_str(te,spec)
    if any(v is None for v in [ps,pm,pn,ss,sm,sn]) or len(np.unique(ss))<2: return None
    bmq,bnq,advq,_,_=qi_attack(ps,ss,pm,sm,pn,sn)
    # full-X 1-NN (features = all common minus target-like minus S cols)
    feat=[c for c in common if c not in scols and str(c).lower() not in {"target","target_bin","label","y","employed","income_high","subscribed","heart_disease"}]
    def codes(df):
        v=label_str(df,spec); return v
    lv={v:i for i,v in enumerate(pd.unique(np.concatenate([ss,sm,sn])))}
    Xs=spiked[feat].astype(np.float32).to_numpy(); Xm=tr[feat].astype(np.float32).to_numpy(); Xn=te[feat].astype(np.float32).to_numpy()
    ys=_code(ss,lv)
    if (~np.isfinite(Xs)).any() or len(np.unique(ys))<2: return (advq,np.nan)
    pm1=_nn(Xs,ys,Xm); pn1=_nn(Xs,ys,Xn)
    bm1=balanced_accuracy_score(_code(sm,lv),pm1); bn1=balanced_accuracy_score(_code(sn,lv),pn1)
    return (advq, bm1-bn1)

rows=[]
for ds,spec in CONTROL:
    for kind in KINDS:
        for frac in FRACS:
            aq=[]; a1=[]
            for seed in B_SEEDS:
                r=build_spiked(ds,spec,BASE_GEN,B_EPS,seed,frac,kind)
                if r is None: continue
                spiked,tr,te,qi,qcols,scols,common=r
                res=two_attacks(spiked,tr,te,qi,scols,common,spec)
                if res is None: continue
                aq.append(res[0]); a1.append(res[1])
            if not aq: continue
            mq,loq,hiq=bca(aq);
            a1f=[x for x in a1 if np.isfinite(x)]
            m1,lo1,hi1=bca(a1f) if len(a1f)>=2 else (np.nanmean(a1f) if a1f else np.nan,np.nan,np.nan)
            rows.append({"dataset":ds,"sensitive_attr":spec,"spike":kind,"frac":frac,
                         "qi_adv":mq,"qi_lo":loq,"qi_hi":hiq,"qi_sig":loq>0,
                         "nn_adv":m1,"nn_lo":lo1,"nn_hi":hi1,"nn_sig":(np.isfinite(lo1) and lo1>0)})
sp=pd.DataFrame(rows); sp.to_csv(OUT/"B_spike_contrast.csv",index=False)
for ds,spec in CONTROL:
    for kind in KINDS:
        s=sp[(sp.dataset==ds)&(sp.sensitive_attr==spec)&(sp.spike==kind)]
        if not len(s): continue
        print(f"\n-- {ds} / S={spec} / {kind}-record spike --")
        print(f"   {'frac':>6s} {'Q-attack adv':>22s} {'sig':>3s} | {'1-NN adv':>22s} {'sig':>3s}")
        for _,r in s.iterrows():
            print(f"   {r.frac:6.3f} {r.qi_adv:+9.4f} [{r.qi_lo:+.3f},{r.qi_hi:+.3f}] {('Y' if r.qi_sig else '.'):>3s} | "
                  f"{r.nn_adv:+9.4f} [{r.nn_lo:+.3f},{r.nn_hi:+.3f}] {('Y' if r.nn_sig else '.'):>3s}")
        qf=s[s.qi_sig].frac.min() if s.qi_sig.any() else np.nan
        nf=s[s.nn_sig].frac.min() if s.nn_sig.any() else np.nan
        print(f"   DETECTION FLOOR: Q-attack={qf}  1-NN={nf}")
print("\nwrote A_*,B_* to",OUT)
