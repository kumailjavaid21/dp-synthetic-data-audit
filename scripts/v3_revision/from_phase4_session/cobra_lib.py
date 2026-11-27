# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/cobra_lib.py --project-root D:\myproject
"""CoBP-RA (Golob/Pentyala/De Cock SoK) port against our cached DP releases.
Reference artifact: github.com/steveng9/Reconstruction @ be48e77 (Zenodo 23181346).
Imports the published marginal_rf_reconstruction verbatim (CoBP-RA registry entry),
bypassing the torch/lightgbm-laden package __init__ via a minimal _encode_qi stub.
Adapter uses the Phase-4 schema-consistent encoding + eligibility. No generator retrain.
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
import importlib.util, sys, types
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

ROOT=_bdma_paths.path(r"C:/Users/Kumail/AppData/Local/Temp/claude/680b45e8bf79f1ad/16c93cf4-35b8-4293-8d6c-6e1d9000a49f/scratchpad/recon_artifact/Reconstruction")
COMMIT="be48e77e68effdb2d64bbe4e7b3aa4be61f0e428"; ZENODO="10.5281/zenodo.23181346"
def _load_attack():
    pkg=types.ModuleType("attacks"); pkg.__path__=[ROOT+"/attacks"]; sys.modules["attacks"]=pkg
    stub=types.ModuleType("attacks.ML_classifiers")
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler
    def _encode_qi(deid,targets,qi,scale=False):   # verbatim from attacks/ML_classifiers.py
        enc=OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1)
        X_train=enc.fit_transform(deid[qi].astype(str)); X_test=enc.transform(targets[qi].astype(str))
        if scale:
            s=StandardScaler(); X_train=s.fit_transform(X_train); X_test=s.transform(X_test)
        return X_train,X_test
    stub._encode_qi=_encode_qi; sys.modules["attacks.ML_classifiers"]=stub
    spec=importlib.util.spec_from_file_location("attacks.marginal_rf",ROOT+"/attacks/marginal_rf.py")
    m=importlib.util.module_from_spec(spec); sys.modules["attacks.marginal_rf"]=m; spec.loader.exec_module(m)
    return m.marginal_rf_reconstruction
COBRA=_load_attack()

# ---- phase4 schema machinery (reuse) ----
SCRATCH=Path(_bdma_paths.path(r"C:\Users\Kumail\AppData\Local\Temp\claude\680b45e8bf79f1ad\16c93cf4-35b8-4293-8d6c-6e1d9000a49f\scratchpad"))
_src=(SCRATCH/"phase4.py").read_text(encoding="utf-8"); _cut=_src.index('if "--smoke" in sys.argv')
P4={}; exec(compile(_src[:_cut],"phase4_defs","exec"),P4)
comp_str=P4["comp_str"]; q_for=P4["q_for"]; label_str=P4["label_str"]; splits=P4["splits"]
read_syn=P4["read_syn"]; GRID=P4["GRID"]; SENS=P4["SENS"]; GENS=P4["GENS"]; EPS=P4["EPS"]; SEEDS=P4["SEEDS"]
CAP=5000; OTHER="\u2209"

def load_cell_df(ds,spec,gen,eps,seed,identity=False):
    """Return (synth_df, mem_df, non_df, qi_cols, 'S') with public-schema encoding,
    or None if ineligible (same rules as phase4: out-of-schema QI->sentinel, synth rows
    with out-of-schema target dropped, >=2 in-schema target classes)."""
    tr,te=splits(ds,seed)
    if identity: synth=tr.copy()
    else:
        p=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
        if not p.exists(): return None
        synth=read_syn(p)
        if len(synth)>CAP: synth=synth.sample(n=CAP,random_state=seed).reset_index(drop=True)
    qi=q_for(ds,spec); qi_cols=[]; cols_s={}; cols_m={}; cols_n={}
    for i,(k,key) in enumerate(qi):
        cs=comp_str(synth,k,key); cm=comp_str(tr,k,key); cn=comp_str(te,k,key)
        if cs is None or cm is None or cn is None: return None
        pub=set(cm.astype(str))|set(cn.astype(str))
        cs=np.where(np.isin(cs.astype(str),list(pub)),cs.astype(str),OTHER)
        nm=f"q{i}"; qi_cols.append(nm); cols_s[nm]=cs; cols_m[nm]=cm.astype(str); cols_n[nm]=cn.astype(str)
    ss=label_str(synth,spec); sm=label_str(tr,spec); sn=label_str(te,spec)
    if ss is None or sm is None or sn is None: return None
    ss=ss.astype(str); sm=sm.astype(str); sn=sn.astype(str)
    lv=set(sm)|set(sn)
    keep=np.isin(ss,list(lv))
    if keep.sum()<2 or len(np.unique(ss[keep]))<2: return None
    synth_df=pd.DataFrame({**{c:cols_s[c][keep] for c in qi_cols},"S":ss[keep]})
    mem_df=pd.DataFrame({**{c:cols_m[c] for c in qi_cols},"S":sm})
    non_df=pd.DataFrame({**{c:cols_n[c] for c in qi_cols},"S":sn})
    return synth_df,mem_df,non_df,qi_cols,"S"

def class_conditional_non(mem_df,non_df,target,rng):
    """Sample non-members to match members' per-class counts of the target."""
    parts=[]
    for cl,cnt in mem_df[target].value_counts().items():
        pool=non_df[non_df[target]==cl]
        if len(pool)==0: continue
        idx=rng.choice(len(pool),size=int(cnt),replace=len(pool)<cnt)
        parts.append(pool.iloc[idx])
    return pd.concat(parts).reset_index(drop=True) if parts else non_df.iloc[:0]

def cobra_correct(synth_df,targets_df,qi_cols,target):
    rec,_,_=COBRA({"attack_params":{}},synth_df,targets_df,qi_cols,[target])
    return (rec[target].values==targets_df[target].values).astype(np.float64)

def rarity_weights(values,ref_counts):
    n=sum(ref_counts.values()); return np.array([n/ref_counts[v] for v in values],dtype=np.float64)

def weighted_score(correct,w): return float((correct*w).sum()/w.sum()) if w.sum()>0 else np.nan

def bca(a,nb=2000,s=20260823):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; n=len(x)
    if n<2: return (float(x.mean()) if n else np.nan,np.nan,np.nan)
    th=float(x.mean()); b=x[np.random.default_rng(s).integers(0,n,size=(nb,n))].mean(1)
    p=min(max(np.mean(b<th),1/(nb+1)),1-1/(nb+1)); z0=norm.ppf(p)
    jk=(x.sum()-x)/(n-1); jb=jk.mean(); den=6*(np.sum((jb-jk)**2)**1.5); ac=(np.sum((jb-jk)**3)/den) if den else 0
    f=lambda z: norm.cdf(z0+(z0+z)/(1-ac*(z0+z)))
    return th,float(np.percentile(b,100*f(norm.ppf(.025)))),float(np.percentile(b,100*f(norm.ppf(.975))))

def run_cell(ds,spec,gen,eps,seed,identity=False,rng=None):
    """Run CoBP-RA on members & class-conditional non-members. Returns dict with
    observed advantage (rarity-weighted score diff) + per-record (correct,S,ref_counts)
    for membership-null + per-record tail. Predictions held fixed for the null."""
    out=load_cell_df(ds,spec,gen,eps,seed,identity=identity)
    if out is None: return None
    synth_df,mem_df,non_df,qi_cols,target=out
    if rng is None: rng=np.random.default_rng(seed)
    non_m=class_conditional_non(mem_df,non_df,target,rng)
    if len(non_m)<2: return None
    cm=cobra_correct(synth_df,mem_df,qi_cols,target)
    cn=cobra_correct(synth_df,non_m,qi_cols,target)
    ref=pd.concat([mem_df[target],non_m[target]]).value_counts().to_dict()  # common rarity ref
    wm=rarity_weights(mem_df[target].values,ref); wn=rarity_weights(non_m[target].values,ref)
    adv=weighted_score(cm,wm)-weighted_score(cn,wn)
    return dict(adv=adv,cm=cm,cn=cn,Sm=mem_df[target].values,Sn=non_m[target].values,ref=ref,
                n_mem=len(cm),n_non=len(cn))

def membership_null(res,B=2000,seed=20260823):
    """Permute member/non indicator WITHIN target-class strata (hold (Q,S)+prediction
    fixed); recompute rarity-weighted advantage. Returns draws array."""
    rng=np.random.default_rng(seed)
    cm,cn,Sm,Sn,ref=res["cm"],res["cn"],res["Sm"],res["Sn"],res["ref"]
    ntot=sum(ref.values())
    classes=np.unique(np.concatenate([Sm,Sn]))
    # per-class pooled (correct, weight); within-stratum permute into mem'/non'
    strata=[]
    for cl in classes:
        c=np.concatenate([cm[Sm==cl],cn[Sn==cl]]); w=ntot/ref[cl]
        nm=int((Sm==cl).sum())
        strata.append((c,w,nm))
    draws=np.empty(B)
    for b in range(B):
        num_m=0.0; den_m=0.0; num_n=0.0; den_n=0.0
        for c,w,nm in strata:
            perm=rng.permutation(len(c)); cmv=c[perm[:nm]]; cnv=c[perm[nm:]]
            num_m+=cmv.sum()*w; den_m+=len(cmv)*w; num_n+=cnv.sum()*w; den_n+=len(cnv)*w
        draws[b]=(num_m/den_m if den_m else np.nan)-(num_n/den_n if den_n else np.nan)
    return draws
