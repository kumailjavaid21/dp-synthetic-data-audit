# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_lib.py --project-root D:\myproject
"""Synth-MIA ensemble port against cached DP releases.
Artifact: github.com/joshward96/Synth-MIA @ 0981eadb (no release/PyPI; commit pinned).
Runs the 10 published attacks on our member / size-matched non-member split, aligning
features with the project's MIA feature pipeline (joint OHE + StandardScaler fit on member).
No generator retraining.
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
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
MIA=_bdma_paths.path(r"C:/Users/Kumail/AppData/Local/Temp/claude/680b45e8bf79f1ad/16c93cf4-35b8-4293-8d6c-6e1d9000a49f/scratchpad/mia_artifact/Synth-MIA")
sys.path.insert(0,MIA)
import synth_mia.attackers as ATK
COMMIT="0981eadb7558232461d0c6d9ff38f7a0aab5ba90"
ATTACKS=list(ATK.__all__)   # GenLRA,DCR,DCRDiff,LOGAN,DOMIAS,DPI,MC,Classifier,LocalNeighborhood,DensityEstimate
# project harness for raw train/test/synth
sys.path.insert(0, _bdma_paths.path(r"D:/myproject"))
sys.path.insert(0, _bdma_paths.path(r"D:/myproject/scripts"))
import analysis_10e as AE
from dp_tabaudit.datasets import get_dataset
from dp_tabaudit.attacks._common import drop_leaky_cols
GRID=Path(_bdma_paths.path(r"D:/myproject"))/"outputs_v2"/"grid"; CAP=5000
_RAW={}
def _raw(ds):
    if ds not in _RAW:
        o=get_dataset(ds); _RAW[ds]=(o.load_train().reset_index(drop=True),o.load_test().reset_index(drop=True))
    return _RAW[ds]

def _align4(member,non,ref,synth):
    m=drop_leaky_cols(member); n=drop_leaky_cols(non,m); r=drop_leaky_cols(ref,m); s=drop_leaky_cols(synth,m)
    common=sorted(set(m.columns)&set(n.columns)&set(r.columns)&set(s.columns))
    if not common: return None
    comb=pd.get_dummies(pd.concat([m[common],n[common],r[common],s[common]],ignore_index=True),drop_first=False)
    sizes=[len(m),len(n),len(r),len(s)]; cut=np.cumsum([0]+sizes)
    arrs=[comb.iloc[cut[i]:cut[i+1]].to_numpy(np.float32) for i in range(4)]
    sc=StandardScaler().fit(arrs[0])
    return [sc.transform(a).astype(np.float32) for a in arrs]  # mem,non,ref,synth

def load_cell_mia(ds,gen,eps,seed,identity=False,spike_frac=0.0):
    """Return (mem,non,ref,synth) aligned arrays + labels, or None.
    member=train sample, non=size-matched test sample, ref=DISJOINT train sample.
    identity: synth = the exact member rows (members are verbatim in the release)."""
    tr,te=_raw(ds)
    n=min(CAP,len(tr)//2,len(te))
    if n<10: return None
    rng=np.random.default_rng(seed)
    perm=rng.permutation(len(tr)); mem_df=tr.iloc[perm[:n]].reset_index(drop=True); ref_df=tr.iloc[perm[n:2*n]].reset_index(drop=True)
    non_df=te.sample(n=n,random_state=seed).reset_index(drop=True)
    if identity:
        synth=mem_df.copy()                      # members verbatim in the release
    else:
        p=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
        if not p.exists(): return None
        synth=AE.load_synth(GRID,ds,gen,eps,seed)
        if synth is None: return None
        if len(synth)>CAP: synth=synth.sample(n=CAP,random_state=seed).reset_index(drop=True)
    if spike_frac>0:   # partial-record spike: inject member rows into the release
        nspk=int(round(spike_frac*len(synth)))
        if nspk>0:
            sidx=rng.choice(len(mem_df),size=nspk,replace=len(mem_df)<nspk)
            cols=[c for c in mem_df.columns if c in synth.columns]
            synth=pd.concat([synth.iloc[:max(len(synth)-nspk,0)], mem_df.iloc[sidx][cols]],ignore_index=True)
    al=_align4(mem_df,non_df,ref_df,synth)
    if al is None: return None
    mem,non,ref,syn=al
    y=np.concatenate([np.ones(len(mem)),np.zeros(len(non))]).astype(int)
    return dict(mem=mem,non=non,ref=ref,synth=syn,y=y,n=n)

_INSTANCES=None
def attack_instances():
    global _INSTANCES
    if _INSTANCES is None:
        _INSTANCES={}
        for nm in ATTACKS:
            try: _INSTANCES[nm]=getattr(ATK,nm)()
            except Exception as e: _INSTANCES[nm]=("ERR",str(e))
    return _INSTANCES

def mia_advantage(y,scores):
    """Yeom MIA advantage = max_t (TPR - FPR); plus AUC."""
    s=np.asarray(scores,float)
    if not np.all(np.isfinite(s)):
        s=np.where(np.isposinf(s),np.nanmax(s[np.isfinite(s)],initial=0)+1,
                   np.where(np.isneginf(s),np.nanmin(s[np.isfinite(s)],initial=0)-1,np.nan_to_num(s)))
    try: auc=roc_auc_score(y,s)
    except Exception: auc=0.5
    fpr,tpr,_=roc_curve(y,s); adv=float(np.max(tpr-fpr))
    return adv,float(auc),fpr,tpr

def tpr_at_fpr(fpr,tpr,target):
    import numpy as np
    idx=np.searchsorted(fpr,target,side="right")-1
    return float(tpr[max(idx,0)])
