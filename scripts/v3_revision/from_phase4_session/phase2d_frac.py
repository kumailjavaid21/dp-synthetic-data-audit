# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2d_frac.py --project-root D:\myproject
"""Phase 2d - memorization-fraction detection limit + empirical saturation ceiling.

Inject verbatim member duplicates (exact-duplicate spike, cf. Track-C build_spike)
into a real DP synth (dp_aim @ eps=1) at increasing fraction p, run the ACTUAL
MIA pipeline (knn_mia + learning_mia, reusing the project's attack code and
compute_eps_hat.eps_hat_from_scores), and report eps_hat_op with bootstrap CIs at
each p. Smallest p whose bootstrap CI excludes 0 = detection limit (fraction).
Identity release (synth = full member set) = full memorization = the empirical
saturation ceiling. Writes outputs_v3/phase2d/. Cached synth; no retraining.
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
import sys, time, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

REPO=Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
from dp_tabaudit.attacks._common import prepare_features
from dp_tabaudit.attacks.knn_mia import _knn_score_per_query
from dp_tabaudit.attacks.learning_mia import _compute_attack_features, _impute_nan
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
spec=importlib.util.spec_from_file_location("che",str(REPO/"scripts"/"compute_eps_hat.py"))
che=importlib.util.module_from_spec(spec); spec.loader.exec_module(che)
eps_hat_from_scores=che.eps_hat_from_scores

OUT=REPO/"outputs_v3"/"phase2d"; OUT.mkdir(parents=True,exist_ok=True)
GRID=REPO/"outputs_v2"/"grid"
BASE_GEN="dp_aim"; BASE_EPS=1.0; SEEDS=[11,22,33]
FRACS=[0.0,0.0005,0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1.0]
DATASETS=["acs_pums","uci_adult","uci_bank_marketing","oulad","uci_dropout","uci_heart_disease"]
LABELCOL={"acs_pums":"employed","uci_adult":"income_high","uci_bank_marketing":"subscribed",
          "oulad":"target","uci_dropout":"target_bin","uci_heart_disease":"heart_disease"}
CAP=5000; MAX_SYNTH=5000; LEARN_CAP=3000; B_BOOT=400; DELTA=1e-5

def eps_point_fast(scores,labels):
    order=np.argsort(-scores); ls=labels[order].astype(np.int64)
    cum_tp=np.cumsum(ls==1).astype(float); cum_fp=np.cumsum(ls==0).astype(float)
    npos=cum_tp[-1]; nneg=cum_fp[-1]
    if npos==0 or nneg==0: return 0.0
    tpr=cum_tp/npos; fpr=cum_fp/nneg
    with np.errstate(divide="ignore",invalid="ignore"):
        e1=np.where((fpr>0)&(tpr>DELTA), np.log((tpr-DELTA)/np.where(fpr>0,fpr,1)), -np.inf)
        e2=np.where((tpr<1)&((1-fpr-DELTA)>0), np.log((1-fpr-DELTA)/np.where(tpr<1,1-tpr,1)), -np.inf)
    m=np.max(np.maximum(e1,e2))
    return float(max(0.0,m)) if np.isfinite(m) else 0.0

def knn_scores(enc_train,enc_test,enc_synth,k=5):
    if enc_synth.shape[0]>MAX_SYNTH:
        idx=np.random.default_rng(0).choice(enc_synth.shape[0],MAX_SYNTH,replace=False); enc_synth=enc_synth[idx]
    kk=min(k,enc_synth.shape[0])
    sm=_knn_score_per_query(enc_train,enc_synth,kk); sn=_knn_score_per_query(enc_test,enc_synth,kk)
    return np.concatenate([sm,sn]), np.concatenate([np.ones(len(sm)),np.zeros(len(sn))])

def learning_scores(enc_train,enc_test,enc_synth,seed):
    et=enc_train; ee=enc_test
    if et.shape[0]>LEARN_CAP:
        et=et[np.random.default_rng(seed).choice(et.shape[0],LEARN_CAP,replace=False)]
    if ee.shape[0]>LEARN_CAP:
        ee=ee[np.random.default_rng(seed+1).choice(ee.shape[0],LEARN_CAP,replace=False)]
    es=enc_synth
    if es.shape[0]>MAX_SYNTH:
        es=es[np.random.default_rng(seed+2).choice(es.shape[0],MAX_SYNTH,replace=False)]
    fm,rad=_compute_attack_features(et,es,seed=seed); fn,_=_compute_attack_features(ee,es,seed=seed,radius=rad)
    X=_impute_nan(np.vstack([fm,fn])); y=np.concatenate([np.ones(len(fm)),np.zeros(len(fn))])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.5,stratify=y,random_state=seed)
    clf=GradientBoostingClassifier(n_estimators=200,max_depth=3,random_state=seed).fit(Xtr,ytr)
    ys=clf.predict_proba(Xte)[:,1]
    return ys, yte.astype(np.int64)

def boot_ci(sc,lb,B=B_BOOT,seed=777):
    rng=np.random.default_rng(seed); pos=np.where(lb==1)[0]; neg=np.where(lb==0)[0]
    out=np.empty(B)
    for b in range(B):
        ip=rng.choice(pos,len(pos),replace=True); ine=rng.choice(neg,len(neg),replace=True)
        idx=np.concatenate([ip,ine]); out[b]=eps_point_fast(sc[idx],lb[idx])
    return out

_enc={}
def base_enc(ds,seed):
    """enc_train, enc_test, and the raw train/test/base-synth frames (aligned schema)."""
    key=(ds,seed)
    if key in _enc: return _enc[key]
    o=get_dataset(ds); tr=o.load_train(); te=o.load_test(); lc=LABELCOL[ds]
    n=min(CAP,len(tr),len(te))
    tr=tr.sample(n=min(len(tr),CAP),random_state=seed).reset_index(drop=True)
    te=te.sample(n=min(len(te),CAP),random_state=seed).reset_index(drop=True)
    _enc[key]=(tr,te,lc)
    return _enc[key]

def cell_eps(ds,seed,p,identity=False):
    tr,te,lc=base_enc(ds,seed)
    sp=GRID/ds/BASE_GEN/f"eps{BASE_EPS}"/f"seed{seed}"/"synth.csv"
    if not sp.exists(): return None
    synth=pd.read_csv(sp)
    N=min(CAP,len(tr),len(synth))
    if identity:
        spiked=tr.copy()
    else:
        n_leak=int(round(p*N)); n_base=N-n_leak
        base=synth.sample(n=min(n_base,len(synth)),replace=len(synth)<n_base,random_state=seed) if n_base>0 else synth.iloc[0:0]
        leak=tr.sample(n=n_leak,replace=len(tr)<n_leak,random_state=seed+9) if n_leak>0 else tr.iloc[0:0]
        spiked=pd.concat([leak,base],ignore_index=True)
    et,ee,es=prepare_features(tr.drop(columns=[lc],errors="ignore"),
                              te.drop(columns=[lc],errors="ignore"),
                              spiked.drop(columns=[lc],errors="ignore"))
    if et.shape[1]<5 or (~np.isfinite(es)).any(): return None
    out={"dataset":ds,"seed":seed,"frac":(1.0 if identity else p),"identity":identity}
    # knn
    ks,kl=knn_scores(et,ee,es)
    rk=eps_hat_from_scores(ks,kl); out["knn_eps_lower"]=rk["eps_hat_lower"]; out["knn_eps_point"]=rk["eps_hat_point"]
    kb=boot_ci(ks,kl,seed=seed*7+1)
    # learning
    ls,ll=learning_scores(et,ee,es,seed)
    rl=eps_hat_from_scores(ls,ll); out["learn_eps_lower"]=rl["eps_hat_lower"]; out["learn_eps_point"]=rl["eps_hat_point"]
    lb=boot_ci(ls,ll,seed=seed*7+2)
    out["eps_hat_op_lower"]=max(rk["eps_hat_lower"],rl["eps_hat_lower"])
    out["eps_hat_op_point"]=max(rk["eps_hat_point"],rl["eps_hat_point"])
    opb=np.maximum(kb,lb)
    out["op_boot_lo"]=float(np.percentile(opb,2.5)); out["op_boot_hi"]=float(np.percentile(opb,97.5))
    out["op_boot_med"]=float(np.percentile(opb,50))
    return out

rows=[]; t0=time.time(); i=0; total=len(DATASETS)*len(SEEDS)*(len(FRACS)+1)
for ds in DATASETS:
    for seed in SEEDS:
        for p in FRACS:
            i+=1
            try: r=cell_eps(ds,seed,p)
            except Exception as e: r={"dataset":ds,"seed":seed,"frac":p,"err":str(e)[:80]}
            if r: rows.append(r)
            if i%12==0:
                print(f"  {i}/{total} ({100*i/total:.0f}%) eta={ (time.time()-t0)/i*(total-i)/60:.1f}m",flush=True)
        i+=1
        try: r=cell_eps(ds,seed,1.0,identity=True)
        except Exception as e: r={"dataset":ds,"seed":seed,"identity":True,"err":str(e)[:80]}
        if r: rows.append(r)
    pd.DataFrame(rows).to_csv(OUT/"frac_ladder_cells.csv",index=False)
    print(f"  done {ds} ({(time.time()-t0)/60:.1f}m)",flush=True)
df=pd.DataFrame(rows); df.to_csv(OUT/"frac_ladder_cells.csv",index=False)
print(f"wrote frac_ladder_cells.csv ({len(df)} rows, {(time.time()-t0)/60:.1f}m)")
