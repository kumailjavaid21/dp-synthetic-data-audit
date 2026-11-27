# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_freeze.py --project-root D:\myproject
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
from phase10_common import *
from scipy.stats import linregress


def main():
    cells=readcsv(OLD_CELLS); rows=[]
    for (inst,target,s,n),g in cells.groupby(['instrument','target','seed','n']):
        fit=linregress(g.f,g.advantage); clean=g[g.f==0].iloc[0]; prediction=(clean.tau05-clean.null_mean-fit.intercept)/fit.slope if fit.slope>0 else np.nan
        rows.append({'instrument':inst,'target':target,'seed':s,'n':n,'a_n':fit.intercept,'b_n':fit.slope,'R_squared':fit.rvalue**2,'n_fit_fractions':len(g),'max_fit_f':g.f.max(),'tau05_clean':clean.tau05,'tau05_upper_clean':clean.tau05_upper,'null_mean_clean':clean.null_mean,'null_sd_clean':clean.null_sd,'f_star_requested':prediction,'status':'DEFINED' if fit.slope>0 else 'NOT COMPUTED: nonpositive dose-response slope','source':str(OLD_CELLS)})
    cout(pd.DataFrame(rows),OUT/'FROZEN_PHASE9_FORECAST.csv'); jout({'master_seed':MASTER,'frozen_before_new_grid_scoring':True,'fit_source':str(OLD_CELLS),'fit_fractions':sorted(cells.f.unique().tolist()),'planning_profile':'clean f=0 threshold/mean, fixed before inspecting new spike results','retrospective_main_fit':'The user-requested full-grid fit will be reported separately as retrospective; this frozen old-grid fit provides an additional held-out-extension check.','center_convention':'Literal requested formula uses raw-advantage intercept. The correct raw-intercept crossing is (tau-a)/b; the two agree when the clean null mean is zero. Both will be retained and the actual mean checked.'},OUT/'FROZEN_PROTOCOL.json'); print('FROZEN',len(rows),flush=True)
if __name__=='__main__': main()
