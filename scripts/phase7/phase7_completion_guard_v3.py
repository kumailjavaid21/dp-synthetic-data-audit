# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_completion_guard_v3.py --project-root D:\myproject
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
from phase7_common import *

def main():
    D=OUT/'C_replicate'; cfg=json.loads((D/'C_plan.json').read_text()); cells=pd.read_csv(latest(D/'C_new_seed_cells.csv')); tests=pd.read_csv(latest(D/'C_replication_tests.csv')); failures=pd.read_csv(D/'C_failures.csv'); expected=25; padded=[]; records=[]
    for gen in cfg['generators']:
        good=cells[(cells.generator==gen)&cells.synth_path.notna()][['epsilon','seed']].drop_duplicates(); f=failures[failures.generator==gen]; n=len(good); unavailable=len(f); numeric=int(f.failure_kind.eq('numerical_failure').sum()); interrupted=int(f.failure_kind.eq('interrupted').sum()); notattempted=int(f.failure_kind.eq('not_attempted').sum()); attempted=n+numeric+interrupted
        ix=tests.generator==gen
        for key,value in {'n_requested_releases':expected,'n_generated_releases':n,'n_generation_failures':numeric,'n_unavailable_generation_cells':unavailable,'n_interrupted_fits':interrupted,'n_not_attempted_cells':notattempted,'all_planned_cells_attempted':attempted==expected}.items(): tests.loc[ix,key]=value
        if n<expected:
            tests.loc[ix,'status']='NOT COMPUTED'; tests.loc[ix,'verdict']='NOT COMPUTED'; tests.loc[ix,'reason']='Full fixed-cohort AIM replication could not be completed with the unchanged generator after repeated non-finite marginal/probability failures; partial estimates are descriptive only'
            for key in ['T_obs','p_hat','MC_SE','new_mean','new_ci95_low','new_ci95_high']:
                dst='descriptive_partial_'+key
                if dst not in tests: tests[dst]=np.nan
                mask=ix&tests[dst].isna(); tests.loc[mask,dst]=tests.loc[mask,key]; tests.loc[ix,key]=np.nan
        records.append({'generator':gen,'requested_releases':expected,'generated_releases':n,'numerical_failures':numeric,'interrupted_fits':interrupted,'unattempted_cells':notattempted,'unavailable_cells':unavailable,'attempted_cells':attempted,'full_cohort_complete':n==expected})
        for r in f.to_dict('records'):
            targets=[('attribute','Nacionality'),('attribute',cfg['negative_control']['target'])] if gen=='mst' else [('memorization','Nacionality')]
            for inst,target in targets: padded.append({'generator':gen,'instrument':inst,'target':target,'epsilon':r['epsilon'],'seed':r['seed'],'status':'NOT COMPUTED','reason':r['reason'],'failure_kind':r['failure_kind'],'observed':np.nan,'synth_path':None,'ledger_path':None,'cache_path':None,'cell_id':f"unavailable_{inst}_{gen}_{target}_eps{r['epsilon']}_seed{r['seed']}"})
    if padded: cout(pd.concat([cells,pd.DataFrame(padded)],ignore_index=True),D/'C_new_seed_cells.csv')
    cout(tests,D/'C_replication_tests.csv'); cout(pd.DataFrame(records),D/'C_completion_check.csv'); print(records,flush=True)

if __name__=='__main__': main()
