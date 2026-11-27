# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/support/t4_generate.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import sys
for p in [_bdma_paths.path(r"D:\myproject"), _bdma_paths.path(r"D:\myproject\scripts"), _bdma_paths.path(r"D:\myproject\scripts\v3_revision")]:
    if p not in sys.path: sys.path.insert(0, p)
sys.dont_write_bytecode = True
import warnings
warnings.filterwarnings('ignore')
import json
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from phase5_common import ROOT,OUT,MASTER,seed,csvout,jsonout
from phase5_defs import load_defs
from dp_tabaudit.datasets import get_dataset

DEST=OUT/'T4_unsafe_v2'
DATASETS=['acs_pums','uci_adult','uci_heart_disease']
SEEDS=[11,22,33]

def smote(members,label,n,rng,domain):
    feat=[c for c in members if c!=label]
    X=members[feat].to_numpy(dtype=float); scale=X.std(0); scale[scale==0]=1
    X=X/scale
    y=members[label].to_numpy(); near=np.empty((len(members),5),dtype=int)
    for cl in np.unique(y):
        ix=np.flatnonzero(y==cl); k=min(6,len(ix)); model=NearestNeighbors(n_neighbors=k,n_jobs=1).fit(X[ix])
        indices=model.kneighbors(X[ix],return_distance=False)
        for row,inds in zip(ix,indices):
            cand=ix[inds]; cand=cand[cand!=row]
            if not len(cand): cand=np.array([row])
            near[row]=np.resize(cand,5)
    base=rng.integers(len(members),size=n); partner=near[base,rng.integers(5,size=n)]; lam=rng.random(n)
    result=members.iloc[base].reset_index(drop=True).copy()
    numeric=[]; attrs=domain.get('attributes',{})
    for col in feat:
        spec=attrs.get(col,{})
        if spec.get('type') in {'continuous','ordinal'}:
            a=members[col].to_numpy(float); v=a[base]+lam*(a[partner]-a[base])
            if np.allclose(a,np.round(a)): v=np.round(v)
            result[col]=v; numeric.append(col)
    return result,numeric

def main():
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----')
    allrows=[]
    for mode,f in [('M1',.10),('M1',.25),('M1',.50),('M2',1.)]:
        modefolder=f'{mode}_f{f:.2f}'
        for ds in DATASETS:
            o=get_dataset(ds); domain=o.meta()['mst_domain']; label=o.label_col
            for s in SEEDS:
                dest=DEST/'releases'/modefolder/ds/f'seed{s}'; dest.mkdir(parents=True,exist_ok=True)
                if (dest/'release_meta.json').exists(): allrows.append(json.loads((dest/'release_meta.json').read_text())); continue
                if (dest/'synth.csv').exists(): raise RuntimeError(f'Incomplete existing release: {dest}; will not overwrite')
                members,non=C['splits'](ds,s)
                basepath=ROOT/'outputs_v2/grid'/ds/'mst/eps1.0'/f'seed{s}'/'synth.csv'
                original=pd.read_csv(basepath); n=len(original) if mode=='M1' else len(members)
                n_replace=int(round(n*f)); derived=seed('T4_generation',mode,f,ds,s); rng=np.random.default_rng(derived)
                with threadpool_limits(limits=2): new,numeric=smote(members,label,n_replace,rng,domain)
                if mode=='M1':
                    release=original.copy(); idx=rng.choice(n,n_replace,replace=False)
                    release.iloc[idx]=new[original.columns].to_numpy()
                else: release=new[original.columns]
                with (dest/'synth.csv').open('x',newline='',encoding='utf-8') as fhandle: release.to_csv(fhandle,index=False)
                ledger=pd.read_csv(ROOT/'outputs_v3/phase4/broken_assertions.csv')
                control=ledger[(ledger.dataset==ds)&(ledger.variant=='control_eps1')&(ledger.seed==s)].iloc[0]
                rec={'mode':mode,'fraction':f,'dataset':ds,'seed':s,'derived_seed':derived,'master_seed':MASTER,'n_rows':n,'n_private_rows':n_replace,'synth_path':str(dest/'synth.csv'),'base_path':str(basepath) if mode=='M1' else None,'distance':'Euclidean on member-standardized encoded features excluding label; same utility-target class; k=5, self excluded','numeric_interpolated':numeric,'copied_columns':[c for c in release if c not in numeric],'reported_epsilon':1.0 if mode=='M1' else float('inf'),'actual_epsilon':1.0 if mode=='M1' else float('inf'),'actual_algorithm_dp':False,'assertion_metadata_note':'M1 carries forward the finite base ledger; actual_epsilon field is the reported ledger claim, not a valid bound after private augmentation','delta':float(control.delta),'rho_total':float(control.rho_total) if mode=='M1' else None,'domain_provenance':'codebook','label_col':label,'split':'phase2c min(5000,train,test), pandas sample random_state=primary seed'}
                jsonout(rec,dest/'release_meta.json'); allrows.append(rec); print(mode,f,ds,s,n,n_replace,flush=True)
    csvout(pd.DataFrame(allrows),DEST/'T4_release_inventory.csv')
    jsonout({'M3':'NOT COMPUTED: optional high-epoch CTGAN omitted to prioritize M1/M2 and cached-release analyses','M4':'NOT COMPUTED: dp_ctgan.py does not expose noise_multiplier in its wrapper configuration; no existing code changes allowed'},DEST/'T4_optional_modes.json')

if __name__=='__main__': main()
