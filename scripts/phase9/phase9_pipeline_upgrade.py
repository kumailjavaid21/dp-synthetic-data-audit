# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_pipeline_upgrade.py --project-root D:\myproject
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
    scripts=ROOT/'scripts/v3_revision'; code=(scripts/'phase9_pipeline.py').read_text(encoding='utf-8')
    code=code.replace("print('T2_FINISHED; STARTING_T3',flush=True); jobs=[]", "run('phase9_t2_audit.py','T2_audit'); print('T2_FINISHED; STARTING_T3',flush=True); jobs=[]")
    code=code.replace("run('phase9_figures.py','figures_run')", "run('phase9_figure_env.py','figures_run')\n    run('phase9_validate.py','validation_run')\n    run('phase9_integrity.py','integrity_run')")
    code=code.replace("jout({'status':'COMPUTATION PIPELINE FINISHED; final validation, integrity and report pending','master_seed':MASTER},OUT/'PIPELINE_STATUS.json')", "jout({'status':'ALL STAGES ATTEMPTED; see individual task statuses','master_seed':MASTER},OUT/'PIPELINE_STATUS.json')\n    log=fresh(OUT/'report_publish.log')\n    with log.open('x',encoding='utf-8') as handle: proc=subprocess.run([str(PY),'-I','-B',str(SCRIPTS/'phase9_report_v2.py')],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))\n    print('PUBLICATION_EXIT',proc.returncode,log,flush=True)")
    with (scripts/'phase9_pipeline_v2.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_report.py').read_text(encoding='utf-8')
    code=code.replace("f(g[g.n==n].smallest_detected_f_AM2.iloc[0]) if len(g[g.n==n]) else 'NC'", "(f(g[g.n==n].smallest_detected_f_AM2.iloc[0]) if pd.notna(g[g.n==n].smallest_detected_f_AM2.iloc[0]) else ('none' if g[g.n==n].n_evaluable_positive_f.iloc[0]>0 else 'NC')) if len(g[g.n==n]) else 'NC'")
    with (scripts/'phase9_report_v2.py').open('x',encoding='utf-8') as f: f.write(code)
    print('Created upgraded pipeline and report',flush=True)
if __name__=='__main__': main()
