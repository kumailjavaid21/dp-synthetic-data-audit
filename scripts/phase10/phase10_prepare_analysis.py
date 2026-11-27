# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_prepare_analysis.py --project-root D:\myproject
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
import ast


def main():
    scripts=ROOT/'scripts/v3_revision'; code=(scripts/'phase10_analyze.py').read_text(encoding='utf-8')
    code=code.replace('abs(b)>1e-15','abs(b)>1e-12').replace('if b>0','if b>1e-12').replace('r.b_n>0','r.b_n>1e-12').replace('(g.b_n>0)','(g.b_n>1e-12)').replace('(g.b_n<=0)','(g.b_n<=1e-12)')
    code=code.replace("'status':r.status", "'status':('DEFINED' if r.b_n>1e-12 else 'NONPOSITIVE OR NUMERICALLY ZERO SLOPE')")
    code=code.replace('NONPOSITIVE SLOPE: formula is not an increasing-dose floor','NONPOSITIVE OR NUMERICALLY ZERO SLOPE: no increasing-dose floor formula')
    path=scripts/'phase10_analyze_v2.py'
    with path.open('x',encoding='utf-8') as f: f.write(code)
    ast.parse(code,str(path))
    jout({'threshold_profile':'Each clean f=0 cell, fixed before looking at the extension','main_regression':'Unweighted OLS advantage versus fraction on the full 10-point grid including f=0, separately by instrument/target/seed/n; retrospective','additional_forecast':'The six Phase9 fractions only, frozen in FROZEN_PHASE9_FORECAST.csv before extension scoring','slope_zero_tolerance':1e-12,'continuous_prediction':'Literal requested (tau05_clean-null_mean_clean-a_n)/b_n; nonnegative version used for physical floor comparisons only when slope>tolerance','centering_check':'Also store (tau05_clean-a_n)/b_n, appropriate for a raw-advantage intercept; empirical clean null means will quantify any difference','ratio_orientation':'predicted / observed, over complete positive-slope uncensored pairs; negative f* truncated at zero','censoring':'NONE ≤ 0.10 is right-censoring, never substituted with 0.10 for correlation/ratio','figure':'Observed AM2 floors plus the median of all three valid per-split 5% formula predictions; these are different significance rules, explicitly labeled','additional_level_matched_check':'A secondary AM2-normal grid forecast uses the same linear signal fits and clean null means/SDs','vote_rule':'At least 2/3 individual split rejections is descriptive, not a calibrated arbitrary-dependence p-value','rare_flag':'More than 50% of sum of fixed-cell variances due to N_k<10; MIXED flags dominating cells without aggregate dominance','master_seed':MASTER},OUT/'ANALYSIS_PROTOCOL.json'); print('ANALYSIS_PROTOCOL_READY',flush=True)
if __name__=='__main__': main()
