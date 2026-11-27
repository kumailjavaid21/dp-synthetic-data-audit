# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/support/t3_config_pvalues_v3.py --project-root D:\myproject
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
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from phase5_common import OUT,MASTER,csvout,jsonout,adjust
from t3_config_pvalues_v2 import main as run_v2

DEST=OUT/'T3_multiplicity'; CK=DEST/'checkpoints'

def finalize():
    families=[]; tolerance=1e-12
    for name,prefix,expected in [('attribute','config_attribute_',49),('memorization','config_memorization_v2_',82)]:
        rows=[]
        for p in CK.glob(prefix+'*.json'):
            if '_v2.json' in p.name: continue
            row=json.loads(p.read_text()); ds=row['dataset']; gen=row['generator']; spec=row['sensitive_attr']
            nullname=f'null_attribute_{ds}_{gen}_{spec}.npz' if name=='attribute' else f'null_memorization_v2_{ds}_{gen}_{spec}.npz'
            dr=np.load(CK/nullname)['draws']; obs=row['T_obs']
            count=int(np.sum((dr>obs)|np.isclose(dr,obs,atol=tolerance,rtol=0)))
            row['p_raw_before_numerical_tie_guard']=row['p_raw']; row['p_raw']=(1+count)/(len(dr)+1); row['ge_count']=count; row['numerical_tie_tolerance']=tolerance; rows.append(row)
        if len(rows)!=expected: raise RuntimeError(f'Incomplete {name}: {len(rows)} of {expected}')
        df=pd.DataFrame(rows); df['p_holm_family'],df['p_BY_family']=adjust(df.p_raw); families.append(df.assign(family=name))
    combined=pd.concat(families,ignore_index=True); combined['p_holm_combined'],combined['p_BY_combined']=adjust(combined.p_raw)
    summaries=[]
    for name,g in combined.groupby('family'):
        g=g.copy(); g['panel']='published_and_T2_exact' if name=='attribute' else 'published_memperm'; csvout(g,DEST/f'T3_config_pvalues_{name}.csv')
        low=g.loc[g.p_raw.idxmin()]; n05=int((g.p_raw<=.05).sum()); n01=int((g.p_raw<=.01).sum())
        summaries.append({'family':name,'n_configs':len(g),'raw_005':n05,'raw_001':n01,'Holm_005':int((g.p_holm_family<=.05).sum()),'BY_005':int((g.p_BY_family<=.05).sum()),'combined_Holm_005':int((g.p_holm_combined<=.05).sum()),'combined_BY_005':int((g.p_BY_combined<=.05).sum()),'expected005':len(g)*.05,'binomial_p_illustrative':binomtest(n05,len(g),.05,alternative='greater').pvalue,'smallest_p':low.p_raw,'smallest_config':f'{low.dataset}/{low.generator}/{low.sensitive_attr}','p_changed_by_tie_guard':int((g.p_raw!=g.p_raw_before_numerical_tie_guard).sum())})
    csvout(pd.DataFrame(summaries),DEST/'T3_summary.csv')
    jsonout({'authoritative_entry_point':'t3_config_pvalues_v3.py','master_seed':MASTER,'B':5000,'p_estimator':'(1 + number(null >= observed))/(B + 1)','ties':'absolute tolerance 1e-12, relative tolerance 0, to include mathematically equal statistics differing only by floating-point summation','outputs':'Latest numbered versions of T3_config_pvalues_attribute.csv, T3_config_pvalues_memorization.csv and T3_summary.csv','published_and_T2':'Identical evaluated cell set and predictions; one result applies to both','implementation':'v2 recomputes balanced-accuracy denominators on each joint permutation, including the legacy Nacionality coding case'},DEST/'T3_final_methods.json')
    print(summaries,flush=True)

if __name__=='__main__':
    if '--finalize-only' not in sys.argv: run_v2()
    finalize()
