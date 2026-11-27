# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t1_finalize.py --project-root D:\myproject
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


def main():
    dest=OUT/'T1_exact_null'; validation=readcsv(latest(dest/'T1_validation.csv')); cells=readcsv(latest(dest/'T1_cells_exact.csv'))
    validation['stored_tau_comparison']='NOT COMPUTED: no matching stored cell tau; available Phase7 cell p-values compared separately'
    for i,r in validation.iterrows():
        g=cells[(cells.family==r['family'])&cells.stored_percell_p.notna()]; validation.loc[i,'n_matching_stored_p']=len(g); validation.loc[i,'stored_p_max_abs_error']=g.stored_p_comparison_abs_error.max() if len(g) else np.nan
    cout(validation,dest/'T1_validation.csv'); text=checked(latest(dest/'T1_summary.md')).read_text(encoding='utf-8').replace('NOT COMPUTED; no matching stored per-cell membership tau/p','NOT COMPUTED: no matching stored cell tau; available Phase7 p comparisons reported separately'); mout(text,dest/'T1_summary.md'); print('T1_FINAL_VALIDATION_TABLE',len(validation),flush=True)
if __name__=='__main__': main()
