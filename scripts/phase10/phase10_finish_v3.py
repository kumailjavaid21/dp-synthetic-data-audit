# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_finish_v3.py --project-root D:\myproject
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
import subprocess,traceback


def main():
    start=readj(OUT/'START.json'); scriptdir=ROOT/'scripts/v3_revision'; stopped=[]
    while True:
        pending=[s for s in SEEDS if not (OUT/f'seed{s}/DONE.json').exists() and not (OUT/f'FAILED_seed{s}.json').exists()]
        if not pending: break
        if time.time()>start['scoring_deadline_unix']+30:
            # Only stop our specifically named Phase 10 seed worker processes.
            command="Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'phase10_score.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }"
            subprocess.run(['powershell','-NoProfile','-Command',command],check=True,capture_output=True,text=True)
            for s in pending: jout({'seed':s,'status':'NOT COMPUTED for unfinished cells','reason':'Global scoring deadline; remaining time reserved for requested final artifacts'},OUT/f'FAILED_seed{s}.json')
            stopped=pending; break
        print('WAITING_FOR_SEEDS',pending,'elapsed_minutes',round((time.time()-start['start_unix'])/60,2),flush=True); time.sleep(15)
    scripts=['phase10_analyze_v2.py','phase10_figure.py','phase10_validate.py','phase10_integrity.py','phase10_report_v3.py']
    stage_log=fresh(OUT/'FINALIZATION.jsonl')
    with stage_log.open('x',encoding='utf-8') as progress:
        for name in scripts:
            begin=time.time(); print('RUN',name,flush=True); log=fresh(OUT/'logs'/name.replace('.py','.log')); err=fresh(OUT/'logs'/name.replace('.py','.err'))
            with log.open('x',encoding='utf-8') as stdout,err.open('x',encoding='utf-8') as stderr:
                r=subprocess.run([sys.executable,'-I','-B','-X','utf8',str(scriptdir/name)],stdout=stdout,stderr=stderr)
            progress.write(json.dumps({'script':name,'returncode':r.returncode,'elapsed_seconds':time.time()-begin,'stdout':str(log),'stderr':str(err),'workers_stopped_for_cap':stopped})+'\n'); progress.flush()
            if r.returncode: raise RuntimeError(f'Finalization failed in {name}; see {err}')
            if name=='phase10_validate.py' and not readj(latest(OUT/'VALIDATION.json'))['all_deterministic_checks_passed']: raise RuntimeError('Deterministic validation failed; inspect VALIDATION.json')
    print('PHASE10_COMPLETE',flush=True)


if __name__=='__main__':
    try: main()
    except Exception as e: jout({'reason':str(e),'traceback':traceback.format_exc()},OUT/'FINALIZATION_FAILED.json'); raise
