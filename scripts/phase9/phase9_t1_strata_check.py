# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t1_strata_check.py --project-root D:\myproject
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
from phase9_common import *
from phase8_s2 import get_plan,AGE
from phase5_defs import load_defs


def main():
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); rows=[]
    for family in ['attribute','memorization']:
        plan,_,_=get_plan(family)
        for (ds,target,s),g in plan.groupby(['dataset','sensitive_attr','seed'],sort=True):
            tr,te=C['splits'](ds,int(s)); strata=np.r_[C['label_str'](tr,target),C['label_str'](te,target)].astype(str)
            if (ds,target) in AGE: strata=np.r_[np.digitize(tr[target],C['AGE_EDGES']),np.digitize(te[target],C['AGE_EDGES'])].astype(str)
            for r in g.itertuples():
                S=arrays(r.cache_path,['S'])['S']; dynamic=any(len(np.unique(S[strata==k]))>1 for k in np.unique(strata)); manytoone=any(len(np.unique(strata[S==k]))>1 for k in np.unique(S))
                if not dynamic and manytoone: rows.append({'family':family,'dataset':ds,'target':target,'seed':s,'generator':r.generator,'epsilon':r.epsilon,'cache_path':r.cache_path,'status':'FIXED DENOMINATORS BUT TRUE STRATA FINER THAN SCORED CLASSES'})
    cout(pd.DataFrame(rows,columns=['family','dataset','target','seed','generator','epsilon','cache_path','status']),OUT/'T1_exact_null/T1_finer_strata.csv'); print('N_FIXED_WITH_FINER_STRATA',len(rows),flush=True)
if __name__=='__main__': main()
