# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2c_B2.py --project-root D:\myproject
"""Phase 2c - Part B (v2): spike-detection contrast with the CORRECT lens.

The frac=0 cell already carries the base-cell advantage (a dp_aim property, not a
spike response), so testing adv>0 conflates the two. We instead measure, per seed,
the PAIRED increment  d_adv(frac) = adv(frac) - adv(0), bootstrap its BCa CI over
seeds, and fit the slope of adv vs injection fraction. Detection = increment /
slope significantly > 0. This isolates what each attacker gains FROM the injected
leakage. Same spiked synth feeds both attackers. Cached synth only.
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
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

REPO=Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v3"/"phase2c"; OUT.mkdir(parents=True,exist_ok=True)
GRID=REPO/"outputs_v2"/"grid"
CAP=5000; AGE_EDGES=[25,35,45,55,65]; N_BOOT=5000; CI_SEED=20260812

QI={
 "acs_pums":[("ageband","AGEP"),("ohe","SEX"),("ohe","RAC1P"),("ohe","MAR"),("ohe","NATIVITY")],
 "uci_adult":[("ageband","age"),("ohe","sex"),("ohe","race"),("ohe","native-country"),("ohe","marital-status")],
 "uci_bank_marketing":[("ageband","age"),("ohe","marital"),("ohe","job")],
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
def cols_for(df,specs):
    out=[]
    for (k,key) in specs:
        if k=="ohe": out+=[c for c in df.columns if str(c).startswith(key+"_")]
        elif key in df.columns: out+=[key]
    return out
def label_cols(df,spec):
    return [spec] if spec in df.columns else [c for c in df.columns if str(c).startswith(spec+"_")]
def _code(a,v): return np.array([v[x] for x in a],dtype=np.int64)
def predict_table(ps,ys,P,K):
    M=np.zeros((P,K),dtype=np.int64); np.add.at(M,(ps,ys),1)
    g=int(np.bincount(ys,minlength=K).argmax()); pred=np.full(P,g,dtype=np.int64)
    seen=M.sum(1)>0; pred[seen]=M[seen].argmax(1); return pred
def qi_adv(prof_syn,s_syn,prof_mem,s_mem,prof_non,s_non):
    lv={v:i for i,v in enumerate(pd.unique(np.concatenate([s_syn,s_mem,s_non])))}; K=len(lv)
    pv={v:i for i,v in enumerate(pd.unique(np.concatenate([prof_syn,prof_mem,prof_non])))}; P=len(pv)
    ys=_code(s_syn,lv); pred=predict_table(_code(prof_syn,lv) if False else _code(prof_syn,pv),ys,P,K)
    pm=pred[_code(prof_mem,pv)]; pn=pred[_code(prof_non,pv)]
    return float(balanced_accuracy_score(_code(s_mem,lv),pm))-float(balanced_accuracy_score(_code(s_non,lv),pn))
def _nn(X_syn,y_syn,Xq,batch=500):
    nq=Xq.shape[0]; out=np.empty(nq,dtype=y_syn.dtype); ss=(X_syn*X_syn).sum(1)
    for i in range(0,nq,batch):
        j=min(i+batch,nq); q=Xq[i:j]
        d=(q*q).sum(1,keepdims=True)+ss[None,:]-2*(q@X_syn.T); out[i:j]=y_syn[np.argmin(d,1)]
    return out
def nn_adv(spiked,tr,te,common,scols,spec):
    feat=[c for c in common if c not in scols and str(c).lower() not in
          {"target","target_bin","label","y","employed","income_high","subscribed","heart_disease"}]
    ss=label_str(spiked,spec); sm=label_str(tr,spec); sn=label_str(te,spec)
    lv={v:i for i,v in enumerate(pd.unique(np.concatenate([ss,sm,sn])))}
    Xs=spiked[feat].astype(np.float32).to_numpy()
    if (~np.isfinite(Xs)).any(): return np.nan
    ys=_code(ss,lv)
    if len(np.unique(ys))<2: return np.nan
    pm=_nn(Xs,ys,tr[feat].astype(np.float32).to_numpy()); pn=_nn(Xs,ys,te[feat].astype(np.float32).to_numpy())
    return float(balanced_accuracy_score(_code(sm,lv),pm))-float(balanced_accuracy_score(_code(sn,lv),pn))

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
def bca(a,nb=N_BOOT,s=CI_SEED,al=0.05):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; n=len(x)
    if n<2: return (float(x.mean()) if n else np.nan,np.nan,np.nan)
    th=float(x.mean()); b=x[np.random.default_rng(s).integers(0,n,size=(nb,n))].mean(1)
    p=min(max(np.mean(b<th),1/(nb+1)),1-1/(nb+1)); z0=norm.ppf(p)
    jk=(x.sum()-x)/(n-1); jb=jk.mean(); den=6*(np.sum((jb-jk)**2)**1.5); ac=(np.sum((jb-jk)**3)/den) if den else 0
    f=lambda z: norm.cdf(z0+(z0+z)/(1-ac*(z0+z)))
    return th,float(np.percentile(b,100*f(norm.ppf(al/2)))),float(np.percentile(b,100*f(norm.ppf(1-al/2))))
def slope_ci(x,y,nb=3000,seed=20260812):
    x=np.asarray(x,float); y=np.asarray(y,float); m=np.isfinite(x)&np.isfinite(y); x,y=x[m],y[m]
    if len(x)<3: return (np.nan,np.nan,np.nan)
    A=np.column_stack([x,np.ones_like(x)]); b=np.linalg.lstsq(A,y,rcond=None)[0][0]
    rng=np.random.default_rng(seed); bs=np.empty(nb)
    for i in range(nb):
        idx=rng.integers(0,len(x),len(x)); bs[i]=np.linalg.lstsq(np.column_stack([x[idx],np.ones(len(x))]),y[idx],rcond=None)[0][0]
    return float(b),float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))

def build_spiked(ds,spec,seed,frac,kind,gen="dp_aim",eps=3.0):
    sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
    if not sp.exists(): return None
    synth=read_synth(sp); tr,te=splits(ds,seed); qi=q_for(ds,spec)
    common=[c for c in synth.columns if c in tr.columns and c in te.columns]
    synth=synth[common].copy(); qcols=cols_for(synth,qi); scols=label_cols(synth,spec)
    N=min(CAP,len(synth),len(tr)); n_leak=int(round(frac*N)); n_base=N-n_leak
    rng=np.random.default_rng(seed*100003+(1 if kind=="partial" else 2))
    base=synth.sample(n=n_base,replace=len(synth)<n_base,random_state=seed).reset_index(drop=True) if n_base>0 else synth.iloc[0:0]
    if n_leak>0:
        mem=tr.sample(n=n_leak,replace=len(tr)<n_leak,random_state=seed+9).reset_index(drop=True)
        if kind=="partial":
            inj=synth.sample(n=n_leak,replace=len(synth)<n_leak,random_state=seed+5).reset_index(drop=True)
            for c in qcols+scols:
                if c in mem.columns: inj[c]=mem[c].to_numpy()
        else:
            inj=mem[common].copy().reset_index(drop=True)
            num=inj.select_dtypes(include=[np.number]).columns
            inj[num]=inj[num].to_numpy()+rng.normal(0,0.05,size=(len(inj),len(num)))
        spiked=pd.concat([inj,base],ignore_index=True)
    else: spiked=base
    return spiked,tr,te,qi,scols,common

CONTROL=[("uci_adult","marital-status"),("acs_pums","DIS"),("uci_bank_marketing","education")]
SEEDS=[11,22,33,44,55]; FRACS=[0.0,0.005,0.01,0.02,0.05,0.10,0.20]; KINDS=["partial","neardup"]

cells=[]
for ds,spec in CONTROL:
    for kind in KINDS:
        for frac in FRACS:
            for seed in SEEDS:
                r=build_spiked(ds,spec,seed,frac,kind)
                if r is None: continue
                spiked,tr,te,qi,scols,common=r
                ps=profiles(spiked,qi); pm=profiles(tr,qi); pn=profiles(te,qi)
                ss=label_str(spiked,spec); sm=label_str(tr,spec); sn=label_str(te,spec)
                aq=qi_adv(ps,ss,pm,sm,pn,sn) if all(v is not None for v in [ps,pm,pn]) else np.nan
                an=nn_adv(spiked,tr,te,common,scols,spec)
                cells.append({"dataset":ds,"sensitive_attr":spec,"spike":kind,"frac":frac,"seed":seed,"qi_adv":aq,"nn_adv":an})
cells=pd.DataFrame(cells); cells.to_csv(OUT/"B_spike_cells.csv",index=False)

print("="*98)
print("B. SPIKE-DETECTION CONTRAST  (paired increment over frac=0 and slope vs injection fraction)")
print("   partial-record = member's Q+S with RANDOM other features (the leak the full-X 1-NN is blind to)")
print("="*98)
summ=[]
for ds,spec in CONTROL:
    for kind in KINDS:
        s=cells[(cells.dataset==ds)&(cells.sensitive_attr==spec)&(cells.spike==kind)]
        base={sd:s[(s.seed==sd)&(s.frac==0.0)] for sd in SEEDS}
        print(f"\n-- {ds} / S={spec} / {kind}-record --   (Δ = paired increment over frac 0)")
        print(f"   {'frac':>6s} | {'Q Δadv':>9s} {'Q BCa':>18s} {'sig':>3s} | {'1NN Δadv':>9s} {'1NN BCa':>18s} {'sig':>3s}")
        qrows=[]; nrows=[]
        qfloor=np.nan; nfloor=np.nan
        for frac in FRACS:
            dq=[]; dn=[]
            for sd in SEEDS:
                b=base[sd]
                cur=s[(s.seed==sd)&(s.frac==frac)]
                if len(b) and len(cur):
                    dq.append(float(cur.qi_adv.iloc[0]-b.qi_adv.iloc[0]))
                    dn.append(float(cur.nn_adv.iloc[0]-b.nn_adv.iloc[0]))
            mq,lq,hq=bca(dq); mn,ln,hn=bca(dn)
            qsig=np.isfinite(lq) and lq>0; nsig=np.isfinite(ln) and ln>0
            if frac>0 and qsig and not np.isfinite(qfloor): qfloor=frac
            if frac>0 and nsig and not np.isfinite(nfloor): nfloor=frac
            print(f"   {frac:6.3f} | {mq:+9.4f} [{lq:+.3f},{hq:+.3f}] {('Y' if qsig else '.'):>3s} | "
                  f"{mn:+9.4f} [{ln:+.3f},{hn:+.3f}] {('Y' if nsig else '.'):>3s}")
        bq,blq,bhq=slope_ci(s.frac.to_numpy(),s.qi_adv.to_numpy())
        bn,bln,bhn=slope_ci(s.frac.to_numpy(),s.nn_adv.to_numpy())
        print(f"   SLOPE adv vs frac:  Q={bq:+.4f} [{blq:+.3f},{bhq:+.3f}]  |  1-NN={bn:+.4f} [{bln:+.3f},{bhn:+.3f}]")
        print(f"   DETECTION FLOOR (paired Δ sig>0):  Q-attack={qfloor}   1-NN={nfloor}")
        summ.append({"dataset":ds,"sensitive_attr":spec,"spike":kind,
                     "qi_slope":bq,"qi_slope_lo":blq,"qi_slope_hi":bhq,"qi_floor":qfloor,
                     "nn_slope":bn,"nn_slope_lo":bln,"nn_slope_hi":bhn,"nn_floor":nfloor})
pd.DataFrame(summ).to_csv(OUT/"B_spike_summary.csv",index=False)
print("\nwrote B_spike_cells.csv, B_spike_summary.csv to",OUT)
