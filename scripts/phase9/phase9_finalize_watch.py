# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_finalize_watch.py --project-root D:\myproject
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
import subprocess
PY=ROOT/'venv_scratch_6i1/Scripts/python.exe'; SCRIPTS=ROOT/'scripts/v3_revision'


def main():
    print('WAITING_FOR_COMPUTATION_PIPELINE',flush=True)
    while True:
        log=OUT/'pipeline_v5.log'
        if log.exists() and 'PUBLICATION_EXIT' in log.read_text(encoding='utf-8',errors='replace'): break
        time.sleep(15)
    for script,label in [('phase9_scale_final.py','final_scale'),('phase9_validate_v2.py','final_validation'),('phase9_integrity_v2.py','final_integrity')]:
        log=fresh(OUT/(label+'.log')); t0=time.time()
        with log.open('x',encoding='utf-8') as f: p=subprocess.run([str(PY),'-I','-B',str(SCRIPTS/script)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        jout({'script':script,'exit_code':p.returncode,'seconds':time.time()-t0,'log':str(log)},OUT/(label+'_STATUS.json')); print(label,p.returncode,flush=True)
    log=fresh(OUT/'final_report_publish.log')
    with log.open('x',encoding='utf-8') as f: p=subprocess.run([str(PY),'-I','-B',str(SCRIPTS/'phase9_report_v8.py')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    print('FINALIZATION_REPORT_EXIT',p.returncode,log,flush=True)
if __name__=='__main__': main()
