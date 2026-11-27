# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_last_pipeline.py --project-root D:\myproject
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
    scripts=ROOT/'scripts/v3_revision'; code=(scripts/'phase9_pipeline_v3.py').read_text(encoding='utf-8').replace("run('phase9_t4_joint_v3.py','T4_run')","run('phase9_t4_joint_v4.py','T4_run')")
    code=code.replace("SCRIPTS/'phase9_report_v3.py'","SCRIPTS/'phase9_report_v4.py'")
    with (scripts/'phase9_pipeline_v4.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_report_v3.py').read_text(encoding='utf-8').replace('Each B=4999 draw re-randomizes', 'Constant-predictor eligibility is also recomputed on each new evaluation union across all candidate targets, including targets dropped in the observed union; group draws lacking an eligible target in any release receive statistic -infinity (no test/no rejection). Each B=4999 draw re-randomizes')
    with (scripts/'phase9_report_v4.py').open('x',encoding='utf-8') as f: f.write(code)
    print('ELIGIBILITY_REPLAY_PIPELINE_READY',flush=True)
if __name__=='__main__': main()
