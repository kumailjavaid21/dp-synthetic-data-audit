# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_completion_guard_v2.py --project-root D:\myproject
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
    dest=OUT/'C_replicate'; cfg=json.loads((dest/'C_plan.json').read_text()); cells=pd.read_csv(latest(dest/'C_new_seed_cells.csv')); tests=pd.read_csv(latest(dest/'C_replication_tests.csv')); failure=pd.read_csv(latest(dest/'C_failures.csv')); expected=len(cfg['epsilon_values'])*len(cfg['new_split_seeds']); records=[]; padded=[]
    for gen in cfg['generators']:
        completed=cells[(cells.generator==gen)&cells.synth_path.notna()][['epsilon','seed']].drop_duplicates(); n=len(completed); failed=failure[failure.generator==gen] if len(failure) else failure; nf=failed[['epsilon','seed']].drop_duplicates().shape[0] if len(failed) else 0
        critical=bool(failed.reason.astype(str).str.contains('cap|Dependency',case=False,regex=True).any()) if len(failed) else False
        ix=tests.generator==gen; tests.loc[ix,'n_requested_releases']=expected; tests.loc[ix,'n_generated_releases']=n; tests.loc[ix,'n_generation_failures']=nf; tests.loc[ix,'all_planned_cells_attempted']=n+nf==expected
        records.append({'generator':gen,'expected_releases':expected,'completed_releases':n,'unavailable_release_cells':nf,'all_planned_cells_attempted':n+nf==expected,'runtime_or_dependency_block':critical})
        if critical or n+nf<expected:
            tests.loc[ix,'status']='NOT COMPUTED'; tests.loc[ix,'verdict']='NOT COMPUTED'; tests.loc[ix,'reason']=f'Full replication blocked by runtime/dependency cap or incomplete attempts ({n} generated of {expected}); saved partial estimates are descriptive'
            for key in ['p_hat','T_obs','MC_SE']:
                if key in tests: tests.loc[ix,'descriptive_partial_'+key]=tests.loc[ix,key]; tests.loc[ix,key]=np.nan
        elif nf:
            tests.loc[ix,'generation_note']=f'{nf} generator-failure cells are NOT COMPUTED; primary configuration mean uses the remaining evaluated cells under the unchanged skipped-release/quarantine rule'
        for f in failed.to_dict('records'):
            targets=[('attribute','Nacionality'),('attribute',cfg['negative_control']['target'])] if gen=='mst' else [('memorization','Nacionality')]
            for inst,target in targets:
                padded.append({'generator':gen,'instrument':inst,'target':target,'epsilon':f['epsilon'],'seed':f['seed'],'status':'NOT COMPUTED','reason':f['reason'],'observed':np.nan,'synth_path':None,'ledger_path':None,'cache_path':None,'cell_id':f"unavailable_{inst}_{gen}_{target}_eps{f['epsilon']}_seed{f['seed']}"})
    if padded: cout(pd.concat([cells,pd.DataFrame(padded)],ignore_index=True),dest/'C_new_seed_cells.csv')
    cout(tests,dest/'C_replication_tests.csv'); cout(pd.DataFrame(records),dest/'C_completion_check.csv'); print(records,flush=True)

if __name__=='__main__': main()
