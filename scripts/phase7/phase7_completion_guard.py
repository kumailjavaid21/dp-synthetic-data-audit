# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_completion_guard.py --project-root D:\myproject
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
    dest=OUT/'C_replicate'; cfg=json.loads((dest/'C_plan.json').read_text()); cells=pd.read_csv(latest(dest/'C_new_seed_cells.csv')); tests=pd.read_csv(latest(dest/'C_replication_tests.csv')); expected=len(cfg['epsilon_values'])*len(cfg['new_split_seeds']); records=[]; changed=False
    for gen in cfg['generators']:
        n=cells[cells.generator==gen][['epsilon','seed']].drop_duplicates().shape[0]; complete=n==expected; records.append({'generator':gen,'expected_releases':expected,'completed_releases':n,'complete':complete})
        if not complete:
            ix=tests.generator==gen
            tests.loc[ix,'status']='NOT COMPUTED'; tests.loc[ix,'verdict']='NOT COMPUTED'; tests.loc[ix,'reason']=f'Only {n} of {expected} planned releases completed; any saved partial test is descriptive, not the requested complete replication'
            for key in ['p_hat','T_obs','MC_SE']:
                if key in tests: tests.loc[ix,'descriptive_partial_'+key]=tests.loc[ix,key]; tests.loc[ix,key]=np.nan
            changed=True
    cout(pd.DataFrame(records),dest/'C_completion_check.csv')
    if changed: cout(tests,dest/'C_replication_tests.csv')
    print(records,flush=True)

if __name__=='__main__': main()
