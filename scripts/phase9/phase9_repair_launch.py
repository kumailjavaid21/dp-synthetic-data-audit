# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_repair_launch.py --project-root D:\myproject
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
    scripts=ROOT/'scripts/v3_revision'; bad='phase9_pipeline_v6.py'
    code=(scripts/'phase9_validate.py').read_text(encoding='utf-8')
    code=code.replace("scripts=list((ROOT/'scripts/v3_revision').glob('phase9_*.py'))", "scripts=[p for p in (ROOT/'scripts/v3_revision').glob('phase9_*.py') if p.name!='phase9_pipeline_v6.py']")
    code=code.replace("'n_new_python_scripts_parsed':len(scripts)","'n_new_python_scripts_parsed':len(scripts),'superseded_non_executable_source':['phase9_pipeline_v6.py: indentation error, never executed, preserved under no-overwrite rule']")
    with (scripts/'phase9_validate_v2.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_pipeline_v6.py').read_text(encoding='utf-8').replace("     print('T2_FINISHED", "    print('T2_FINISHED").replace("run('phase9_validate.py','validation_run')","run('phase9_validate_v2.py','validation_run')")
    with (scripts/'phase9_pipeline_v7.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_optimize_check.py').read_text(encoding='utf-8').replace("for p in (ROOT/'scripts/v3_revision').glob('phase9_*.py'): ast.parse", "for p in [p for p in (ROOT/'scripts/v3_revision').glob('phase9_*.py') if p.name!='phase9_pipeline_v6.py']: ast.parse")
    with (scripts/'phase9_optimize_check_v2.py').open('x',encoding='utf-8') as f: f.write(code)
    jout({'superseded_non_executable_source':str(scripts/bad),'reason':'An unexecuted pipeline construction produced an extra indentation space. It is preserved under the no-overwrite/no-delete rule; pipeline_v7 is the corrected executable. Syntax validation explicitly excludes only this superseded artifact and records the exception.','scientific_computation_affected':False},OUT/'EXPERIMENTAL_SOURCE_NOTES.json'); print('LAUNCH_REPAIR_CREATED',flush=True)
if __name__=='__main__': main()
