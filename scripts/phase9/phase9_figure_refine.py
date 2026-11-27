# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_figure_refine.py --project-root D:\myproject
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
    scripts=ROOT/'scripts/v3_revision'; code=(scripts/'phase9_figures.py').read_text(encoding='utf-8')
    changes={"[['tau05','normal_tau05']]":"[['tau05','normal_tau05','null_mean']]","med.n,med.tau05,'o-'":"med.n,med.tau05-med.null_mean,'o-'","med.n,med.normal_tau05,'--'":"med.n,med.normal_tau05-med.null_mean,'--'","'normal_tau05':r.normal_tau05}":"'normal_tau05':r.normal_tau05,'null_mean':r.null_mean,'plotted_centered_tau05':r.tau05-r.null_mean}","check=g[g.check_tau05.notna()].groupby('n').check_tau05.median()":"check=g[g.check_tau05.notna()].assign(centered_check=lambda x:x.check_tau05-x.null_mean).groupby('n').centered_check.median()","rare.n_per_side,rare.tau05,'s-'":"rare.n_per_side,rare.tau05-rare.theoretical_mean,'s-'","rare.theoretical_mean+norm.ppf(.95)*np.sqrt(rare.theoretical_variance)":"norm.ppf(.95)*np.sqrt(rare.theoretical_variance)","'normal_tau05':r.theoretical_mean+norm.ppf(.95)*math.sqrt(r.theoretical_variance)}":"'normal_tau05':r.theoretical_mean+norm.ppf(.95)*math.sqrt(r.theoretical_variance),'null_mean':r.theoretical_mean,'plotted_centered_tau05':r.tau05-r.theoretical_mean}","ylabel='95% null threshold'":"ylabel='Centered 95% threshold: tau - null mean'","fig_scale_law uses clean-release":"fig_scale_law plots tau minus the exact null mean, because unequal class support can give nonzero means; raw tau and null means remain in the source table. It uses clean-release"}
    for old,new in changes.items():
        assert old in code,old; code=code.replace(old,new)
    with (scripts/'phase9_figures_v2.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_figure_env.py').read_text(encoding='utf-8').replace('phase9_figures.py','phase9_figures_v2.py')
    with (scripts/'phase9_figure_env_v2.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_report_v4.py').read_text(encoding='utf-8').replace('Figures overlay convolution thresholds and the closed form;', 'The scale-law figure overlays centered convolution thresholds tau-E(A) and z*.SD; centering is necessary for unequal-support profiles with nonzero null means, and raw tau remains in source tables;')
    with (scripts/'phase9_report_v5.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_pipeline_v4.py').read_text(encoding='utf-8').replace("run('phase9_figure_env.py','figures_run')","run('phase9_figure_env_v2.py','figures_run')").replace("SCRIPTS/'phase9_report_v4.py'","SCRIPTS/'phase9_report_v5.py'")
    with (scripts/'phase9_pipeline_v5.py').open('x',encoding='utf-8') as f: f.write(code)
    print('CENTERED_SCALE_FIGURE_READY',flush=True)
if __name__=='__main__': main()
