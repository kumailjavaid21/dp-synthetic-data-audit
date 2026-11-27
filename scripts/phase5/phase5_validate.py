# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_validate.py --project-root D:\myproject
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
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from phase5_common import ROOT,OUT,seed,adjust,jsonout
from phase5_defs import load_defs
import t3_config_pvalues_v2 as T

def main():
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); T.B=5
    panel=pd.read_csv(ROOT/'outputs_v3/phase2/A_full_measured_panel.csv'); panel=panel[(panel.dataset=='uci_dropout')&(panel.sensitive_attr=='Nacionality')&(panel.seed==11)&(~panel.is_degenerate.astype(bool))].head(3)
    cache={}
    for r in panel.itertuples():
        p=T.CK/f'mem_{r.dataset}__{r.generator}__eps{r.epsilon}__seed{r.seed}__{r.sensitive_attr}.npz'
        if not p.exists(): raise RuntimeError(f'Validation needs pending checkpoint {p}')
        cache[(r.dataset,r.generator,r.epsilon,r.seed,r.sensitive_attr)]=p
    configs,ncell,obs,dr=T.permutation('uci_dropout','Nacionality',panel,cache,C)
    tr,te=C['splits']('uci_dropout',11); canonical=np.r_[C['label_str'](tr,'Nacionality'),C['label_str'](te,'Nacionality')]; member=np.arange(len(canonical))<len(tr)
    rng=np.random.default_rng(seed('T3_joint','uci_dropout','Nacionality',11)); mask=np.zeros((5,len(canonical)),bool)
    for cl in np.unique(canonical):
        ix=np.flatnonzero(canonical==cl); nm=int(member[ix].sum())
        if not nm: continue
        if nm==len(ix): mask[:,ix]=True; continue
        order=np.argpartition(rng.random((5,len(ix))),nm-1,axis=1)[:,:nm]; mask[np.arange(5)[:,None],ix[order]]=True
    brute=np.zeros_like(dr); brute_obs=np.zeros_like(obs)
    def stat(S,correct,m):
        return np.mean([correct[m & (S==c)].mean() for c in np.unique(S[m])])-np.mean([correct[~m & (S==c)].mean() for c in np.unique(S[~m])])
    for r in panel.itertuples():
        a=np.load(cache[(r.dataset,r.generator,r.epsilon,r.seed,r.sensitive_attr)]); j=configs.index(r.generator)
        brute_obs[j]+=stat(a['S'],a['correct'],a['member'])/ncell[r.generator]
        for b in range(5): brute[b,j]+=stat(a['S'],a['correct'],mask[b])/ncell[r.generator]
    attr=pd.read_csv(OUT/'T3_multiplicity/T3_config_pvalues_attribute.csv'); h,y=adjust(attr.p_raw); sy=false_discovery_control(attr.p_raw,method='by')
    result={'joint_null_vs_direct_recomputation_max_error':float(np.max(np.abs(brute-dr))),'observed_vs_direct_recomputation_max_error':float(np.max(np.abs(brute_obs-obs))),'BY_vs_scipy_max_error':float(np.max(np.abs(y-sy))),'validation_target':'uci_dropout/Nacionality, seed11, first 3 measured cells, 5 deterministic shared permutations; includes legacy category-code mismatch','validation_seed':seed('T3_joint','uci_dropout','Nacionality',11)}
    if any(v>1e-12 for k,v in result.items() if k.endswith('max_error')): raise RuntimeError(result)
    jsonout(result,OUT/'VALIDATION.json'); print(result)

if __name__=='__main__': main()
