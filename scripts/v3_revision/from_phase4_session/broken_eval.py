# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/broken_eval.py --project-root D:\myproject
"""Evaluate broken releases + cached DP controls with both instruments (full calibration)
and utility, then emit the contrast table.

Per (dataset, variant, seed):
  - memorization 1-NN advantage (max over the dataset's sensitive attrs) + stratified
    membership-permutation tau.05 (hypergeometric, 2000 draws) -> exceeds tau?
  - attribute-only CM advantage (max over attrs) + stratified membership-perm tau.05 -> exceeds?
  - utility: TSTR 3-classifier mean balanced accuracy vs real test; mean marginal
    total-variation error vs real train (continuous cols decile-binned).
Per (dataset, instrument): identity gate (synth=members -> adv vs tau; must exceed) and
  spike detection floor (inject members into the eps=1 control at fractions).

Reads outputs_v3/phase4/broken/ + cached grid for controls. Writes outputs_v3/phase4/
broken_instruments.csv, broken_identity.csv, broken_spike.csv, broken_contrast.csv.
No retraining; no .tex edits.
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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject")); OUT=REPO/"outputs_v3"/"phase4"; BROKEN=OUT/"broken"
sys.path.insert(0,str(REPO)); sys.path.insert(0,str(REPO/"scripts"))
import analysis_10e as AE
from dp_tabaudit.datasets import get_dataset
SCR=Path(_bdma_paths.path(r"C:\Users\Kumail\AppData\Local\Temp\claude\680b45e8bf79f1ad\16c93cf4-35b8-4293-8d6c-6e1d9000a49f\scratchpad"))
src=(SCR/"phase4.py").read_text(encoding="utf-8"); cut=src.index('if "--smoke" in sys.argv')
P4={}; exec(compile(src[:cut],"p4","exec"),P4)
build_Q=P4["build_Q"]; cm_fit_predict=P4["cm_fit_predict"]; label_str=P4["label_str"]; _code=P4["_code"]
q_for=P4["q_for"]; QI=P4["QI"]; splits=P4["splits"]
SENS={"acs_pums":["DIS"],"uci_adult":["marital-status","sex"],"uci_heart_disease":["cp","sex","thal"]}
DATASETS=["acs_pums","uci_adult","uci_heart_disease"]; SEEDS=[11,22,33]; CAP=5000; B=2000
PERM_SEED=20260825; rng=np.random.default_rng(PERM_SEED)
AGE_EDGES=[25,35,45,55,65]; AGE_ATTR={("acs_pums","AGEP"),("uci_heart_disease","age")}
def _band(c): return np.digitize(pd.to_numeric(pd.Series(c),errors="coerce").to_numpy(float),AGE_EDGES,right=False)

def strat_null(ym,pm,yn,pn,Bn):
    S=np.concatenate([ym,yn]); correct=(np.concatenate([pm,pn])==S).astype(np.int64)
    nm=len(ym); member=np.zeros(len(S),bool); member[:nm]=True; classes=np.unique(S)
    def bacc(mask):
        tot=0.0;cnt=0
        for cl in classes:
            m=mask&(S==cl); t=int(m.sum())
            if t>0: tot+=correct[m].sum()/t; cnt+=1
        return tot/cnt if cnt else np.nan
    obs=bacc(member)-bacc(~member)
    mr=np.zeros((Bn,len(classes)));nr=np.zeros((Bn,len(classes)));mv=np.zeros(len(classes),bool);nv=np.zeros(len(classes),bool)
    for j,cl in enumerate(classes):
        idx=(S==cl);n_c=int(idx.sum());corr=int(correct[idx].sum());nmc=int(member[idx].sum());nnc=n_c-nmc
        mv[j]=nmc>0; nv[j]=nnc>0
        if nmc>0 and nnc>0 and 0<corr<n_c:
            H=rng.hypergeometric(corr,n_c-corr,nmc,size=Bn); mr[:,j]=H/nmc; nr[:,j]=(corr-H)/nnc
        else:
            r=(corr/n_c) if n_c>0 else 0.0; mr[:,j]=r; nr[:,j]=r
    bm=mr[:,mv].mean(1) if mv.any() else np.full(Bn,np.nan); bn=nr[:,nv].mean(1) if nv.any() else np.full(Bn,np.nan)
    return obs,(bm-bn)

def attr_cell(ds,spec,synth,tr,te):
    ss=label_str(synth,spec); sm=label_str(tr,spec); sn=label_str(te,spec)
    if ss is None or sm is None or sn is None: return None
    lv={v:i for i,v in enumerate(pd.unique(np.concatenate([sm,sn])))}
    keep=np.isin(ss,list(lv))
    if keep.sum()<2 or len(np.unique(ss[keep]))<2: return None
    b=build_Q(synth,tr,te,q_for(ds,spec))
    if b is None: return None
    prof_s,prof_m,prof_n,_,_,_=b; prof_s=prof_s[keep]; ss=ss[keep]
    pv={v:i for i,v in enumerate(pd.unique(np.concatenate([prof_s,prof_m,prof_n])))}
    ys=_code(ss,lv); ym=_code(sm,lv); yn=_code(sn,lv)
    pm,pn=cm_fit_predict(prof_s,ys,prof_m,prof_n,lv,pv)
    return ym,pm,yn,pn

def mem_cell(ds,attr,synth,tr,te):
    lt=AE._resolve_attr(tr,attr); ln=AE._resolve_attr(te,attr); ls=AE._resolve_attr(synth,attr)
    if lt is None or ln is None or ls is None: return None
    y_mem,drop=lt; y_non,_=ln; y_syn,_=ls
    if (ds,attr) in AGE_ATTR: y_mem=_band(tr[attr]); y_non=_band(te[attr]); y_syn=_band(synth[attr])
    if len(np.unique(y_syn))<2: return None
    feat=[c for c in tr.columns if c not in drop and c in te.columns and c in synth.columns
          and str(c).lower() not in {"target","target_bin","label","y","heart_disease","income_high","employed","subscribed"}]
    if not feat: return None
    Xm=tr[feat].apply(pd.to_numeric,errors="coerce").fillna(0).astype(np.float32).to_numpy()
    Xn=te[feat].apply(pd.to_numeric,errors="coerce").fillna(0).astype(np.float32).to_numpy()
    Xs=synth[feat].apply(pd.to_numeric,errors="coerce").fillna(0).astype(np.float32).to_numpy()
    r=np.random.default_rng(0); y_syn=np.asarray(y_syn)
    if Xs.shape[0]>CAP: i=r.choice(Xs.shape[0],CAP,replace=False); Xs=Xs[i]; y_syn=y_syn[i]
    pm=AE._brute_1nn_predict(Xs,y_syn,Xm); pn=AE._brute_1nn_predict(Xs,y_syn,Xn)
    return y_mem,pm,y_non,pn

def load_synth(ds,variant,seed):
    if variant.startswith("control_eps"):
        eps=variant.replace("control_eps",""); p=REPO/"outputs_v2"/"grid"/ds/"mst"/f"eps{float(eps)}"/f"seed{seed}"/"synth.csv"
    else:
        p=BROKEN/ds/variant/f"seed{seed}"/"synth.csv"
    return pd.read_csv(p) if p.exists() else None

def eval_instruments(ds,variant,seed,synth,tr,te):
    """Return per-instrument (obs_adv_max, tau05, exceeds) pooling attrs' nulls."""
    out={}
    for inst,cellfn,attrs in [("mem",mem_cell,SENS[ds]),("attr",attr_cell,SENS[ds])]:
        advs=[]; draws=[]
        for a in attrs:
            c=cellfn(ds,a,synth,tr,te)
            if c is None: continue
            obs,dr=strat_null(*c,B); advs.append(obs); draws.append(dr)
        if not advs: out[inst]=(np.nan,np.nan,False); continue
        pooled=np.concatenate(draws); tau=float(np.quantile(pooled,0.95)); mx=float(np.nanmax(advs))
        out[inst]=(mx,tau,bool(mx>tau))
    return out

def utility(ds,synth,tr,te,label_col):
    # TSTR 3-clf mean
    def numX(df,cols): return df[cols].apply(pd.to_numeric,errors="coerce").fillna(0).astype(np.float32).to_numpy()
    feat=[c for c in tr.columns if c!=label_col]
    yte=pd.to_numeric(te[label_col],errors="coerce").fillna(0).astype(int).to_numpy(); Xte=numX(te,feat)
    ysy=pd.to_numeric(synth[label_col],errors="coerce"); m=ysy.notna().to_numpy()
    Xsy=numX(synth,feat)[m]; ysy=ysy[m].astype(int).to_numpy()
    accs=[]
    if len(np.unique(ysy))>=2:
        for clf in [LogisticRegression(max_iter=500),RandomForestClassifier(n_estimators=80,random_state=0,n_jobs=1),
                    GradientBoostingClassifier(n_estimators=60,random_state=0)]:
            try: clf.fit(Xsy,ysy); accs.append(balanced_accuracy_score(yte,clf.predict(Xte)))
            except Exception: pass
    tstr=float(np.mean(accs)) if accs else np.nan
    # marginal TV error vs train
    tvs=[]
    for c in tr.columns:
        a=pd.to_numeric(tr[c],errors="coerce"); b=pd.to_numeric(synth[c],errors="coerce")
        if a.notna().mean()>0.9 and a.nunique()>15:  # continuous -> decile bins on train
            edges=np.unique(np.quantile(a.dropna(),np.linspace(0,1,11)))
            if len(edges)<3: continue
            pa=np.histogram(a.dropna(),edges)[0]/max(a.notna().sum(),1)
            pb=np.histogram(b.dropna(),edges)[0]/max(b.notna().sum(),1)
        else:
            va=tr[c].astype(str).value_counts(normalize=True); vb=synth[c].astype(str).value_counts(normalize=True)
            idx=va.index.union(vb.index); pa=va.reindex(idx,fill_value=0).to_numpy(); pb=vb.reindex(idx,fill_value=0).to_numpy()
        tvs.append(0.5*np.abs(pa-pb).sum())
    return tstr,float(np.mean(tvs)) if tvs else np.nan

# ---------------- main ----------------
VARIANTS=["non_private","p1_violation","mis_accounted","control_eps1","control_eps2","control_eps3"]
rows=[]; t0=time.time()
for ds in DATASETS:
    o=get_dataset(ds); meta=dict(o.meta()); label_col=meta.get("label_col") or o.label_col
    for variant in VARIANTS:
        for seed in SEEDS:
            synth=load_synth(ds,variant,seed)
            if synth is None: continue
            tr,te=splits(ds,seed)
            inst=eval_instruments(ds,variant,seed,synth,tr,te)
            tstr,tv=utility(ds,synth,tr,te,label_col)
            rows.append({"dataset":ds,"variant":variant,"seed":seed,
                "mem_adv":inst["mem"][0],"mem_tau05":inst["mem"][1],"mem_exceeds":inst["mem"][2],
                "attr_adv":inst["attr"][0],"attr_tau05":inst["attr"][1],"attr_exceeds":inst["attr"][2],
                "tstr_balacc":tstr,"marginal_tv_err":tv})
            print(f"  {ds}/{variant}/s{seed}: mem {inst['mem'][0]:+.3f}>{inst['mem'][1]:.3f}?{inst['mem'][2]} "
                  f"attr {inst['attr'][0]:+.3f}>{inst['attr'][1]:.3f}?{inst['attr'][2]} tstr={tstr:.3f} tv={tv:.3f} ({(time.time()-t0)/60:.1f}m)",flush=True)
I=pd.DataFrame(rows); I.to_csv(OUT/"broken_instruments.csv",index=False)

# identity gate (synth = members) per dataset+instrument
idrows=[]
for ds in DATASETS:
    for seed in SEEDS:
        tr,te=splits(ds,seed)
        for inst,cellfn in [("mem",mem_cell),("attr",attr_cell)]:
            advs=[];draws=[]
            for a in SENS[ds]:
                c=cellfn(ds,a,tr.copy(),tr,te)   # synth = members verbatim
                if c is None: continue
                obs,dr=strat_null(*c,B); advs.append(obs); draws.append(dr)
            if advs:
                tau=float(np.quantile(np.concatenate(draws),0.95))
                idrows.append({"dataset":ds,"seed":seed,"instrument":inst,"id_adv":float(np.nanmax(advs)),"tau05":tau,"gate_pass":bool(np.nanmax(advs)>tau)})
ID=pd.DataFrame(idrows); ID.to_csv(OUT/"broken_identity.csv",index=False)
idg=ID.groupby("instrument").gate_pass.mean() if len(ID) else None

# spike power: inject members into eps=1 control at fractions; tau held FIXED at the
# clean (unspiked) control's membership-perm tau.05 (standard MDE/power curve).
sprows=[]; FRACS=[0.0,0.01,0.02,0.05,0.1,0.25,0.5,1.0]
for ds in DATASETS:
    for inst,cellfn in [("mem",mem_cell),("attr",attr_cell)]:
        # fixed reference tau from unspiked eps=1 control (pooled over seeds+attrs)
        refd=[]
        for seed in SEEDS:
            base=load_synth(ds,"control_eps1",seed)
            if base is None: continue
            tr,te=splits(ds,seed)
            for a in SENS[ds]:
                c=cellfn(ds,a,base,tr,te)
                if c is not None: refd.append(strat_null(*c,1000)[1])
        if not refd: continue
        tau_ref=float(np.quantile(np.concatenate(refd),0.95))
        floor=None
        for f in FRACS:
            vals=[]
            for seed in SEEDS:
                base=load_synth(ds,"control_eps1",seed)
                if base is None: continue
                tr,te=splits(ds,seed)
                nspk=int(round(f*len(base)))
                if nspk>0:
                    inj=tr.sample(n=min(nspk,len(tr)),random_state=seed,replace=nspk>len(tr))
                    syn=pd.concat([base.iloc[:max(len(base)-nspk,0)],inj[base.columns.intersection(tr.columns)]],ignore_index=True)
                else: syn=base
                best=[]
                for a in SENS[ds]:
                    c=cellfn(ds,a,syn,tr,te)
                    if c is None: continue
                    best.append(strat_null(*c,50)[0])   # observed advantage only
                if best: vals.append(max(best))
            if vals:
                mv=float(np.mean(vals)); sig=mv>tau_ref
                sprows.append({"dataset":ds,"instrument":inst,"frac":f,"obs_adv":mv,"tau_ref":tau_ref,"sig":sig})
                if sig and f>0 and floor is None: floor=f
        sprows.append({"dataset":ds,"instrument":inst,"frac":"FLOOR","obs_adv":floor,"tau_ref":tau_ref,"sig":None})
SP=pd.DataFrame(sprows); SP.to_csv(OUT/"broken_spike.csv",index=False)

# ---------------- contrast table ----------------
A=pd.read_csv(OUT/"broken_assertions.csv")
agg=I.groupby(["dataset","variant"]).agg(mem_adv=("mem_adv","max"),mem_exc=("mem_exceeds","max"),
     attr_adv=("attr_adv","max"),attr_exc=("attr_exceeds","max"),tstr=("tstr_balacc","mean"),
     tv=("marginal_tv_err","mean")).reset_index()
asr=A.groupby(["dataset","variant"]).agg(A1=("A1_domain_private","max"),A2=("A2_budget_misaccounted","max"),
     A3=("A3_no_meaningful_dp","max")).reset_index()
C=agg.merge(asr,on=["dataset","variant"],how="left")
C["any_assertion"]=C[["A1","A2","A3"]].fillna(False).any(axis=1)
C["any_instrument"]=C[["mem_exc","attr_exc"]].fillna(False).any(axis=1)
C["DETECTED"]=C["any_assertion"]|C["any_instrument"]
C=C.sort_values(["dataset","variant"]); C.to_csv(OUT/"broken_contrast.csv",index=False)
print("\n[CONTRAST TABLE]");
print(C[["dataset","variant","A1","A2","A3","mem_adv","mem_exc","attr_adv","attr_exc","tstr","tv","DETECTED"]].to_string(index=False))
if idg is not None: print(f"\nidentity gate pass rate: {idg.to_dict()}")
print("\nspike detection floors (frac where obs_adv first exceeds fixed control tau.05):")
print(SP[SP.frac=='FLOOR'][['dataset','instrument','obs_adv','tau_ref']].to_string(index=False))
print("\nwrote broken_instruments.csv, broken_identity.csv, broken_spike.csv, broken_contrast.csv")
