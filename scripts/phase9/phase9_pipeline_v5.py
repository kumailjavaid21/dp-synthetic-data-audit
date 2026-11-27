# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_pipeline_v5.py --project-root D:\myproject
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
import subprocess,traceback
PY=ROOT/'venv_scratch_6i1/Scripts/python.exe'; SCRIPTS=ROOT/'scripts/v3_revision'


def create_versions():
    p=SCRIPTS/'phase9_t3_cases.py'
    if not p.exists():
        code=(SCRIPTS/'phase9_t3_nullsim.py').read_text(encoding='utf-8').split("if __name__=='__main__':")[0]
        code+='''if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset',required=True); ap.add_argument('--generator',required=True); ap.add_argument('--epsilon',required=True,type=float); args=ap.parse_args()
    cp=prepare(args.dataset,args.generator,args.epsilon); a=arrays(cp)
    for target in [k[2:] for k in a if k.startswith('S_')]:
        for inst in ['attribute','memorization']:
            for design,h in [('shared90',90),('shared885',885),('overlapping',885),('independent',885)]: one(args.dataset,args.generator,args.epsilon,target,inst,design,h,cp)
    print('T3_SHARD_COMPLETE',args.dataset,args.generator,args.epsilon,flush=True)
'''
        with p.open('x',encoding='utf-8') as f: f.write(code)
    p=SCRIPTS/'phase9_t4_joint_v2.py'
    if not p.exists():
        code=(SCRIPTS/'phase9_t4_joint.py').read_text(encoding='utf-8').replace('bool(gate.gate_pass.all())','bool(gate.gate_pass.all() and len(gate)==192)')
        with p.open('x',encoding='utf-8') as f: f.write(code)
    p=SCRIPTS/'phase9_t5_bench_v2.py'
    if not p.exists():
        code=(SCRIPTS/'phase9_t5_bench.py').read_text(encoding='utf-8'); start=code.index('def memory():'); end=code.index('\n\ndef worker',start)
        code=code[:start]+'''def memory():
    kernel=ctypes.windll.kernel32; kernel.GetCurrentProcess.restype=ctypes.c_void_p
    api=ctypes.windll.psapi.GetProcessMemoryInfo; api.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong]; api.restype=ctypes.c_int
    c=Counters(); c.cb=ctypes.sizeof(c)
    if not api(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb): raise ctypes.WinError()
    assert c.PeakWorkingSetSize>0
    return int(c.PeakWorkingSetSize)
''' +code[end:]
        with p.open('x',encoding='utf-8') as f: f.write(code)


def run(script,label,args=None):
    log=fresh(OUT/(label+'.log')); start=time.time()
    with log.open('x',encoding='utf-8') as f:
        p=subprocess.run([str(PY),'-I','-B',str(SCRIPTS/script)]+(args or []),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    info={'stage':label,'script':script,'exit_code':p.returncode,'seconds':time.time()-start,'log':str(log)}; jout(info,OUT/(label+'_STATUS.json')); print(info,flush=True); return p.returncode


def main():
    create_versions(); print('WAITING_T2',flush=True)
    while not (OUT/'T2_bigdata/T2_STATUS.json').exists(): time.sleep(15)
    run('phase9_t2_audit.py','T2_audit'); run('phase9_seed_ledger.py','seed_ledger'); print('T2_FINISHED; STARTING_T3',flush=True); jobs=[]; logs=OUT/'T3_nullsim/logs'; logs.mkdir(exist_ok=True)
    for ds in ['acs_pums','uci_adult']:
        for gen in ['mst','dp_ctgan']:
            for eps in [1.,5.]:
                log=fresh(logs/f'{ds}_{gen}_{eps}.log'); handle=log.open('x',encoding='utf-8'); p=subprocess.Popen([str(PY),'-I','-B',str(SCRIPTS/'phase9_t3_cases.py'),'--dataset',ds,'--generator',gen,'--epsilon',str(eps)],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)); jobs.append((ds,gen,eps,p,handle,log)); print('T3_STARTED',ds,gen,eps,p.pid,flush=True)
    failures=[]
    for ds,gen,eps,p,handle,log in jobs:
        rc=p.wait(); handle.close()
        if rc: failures.append({'dataset':ds,'generator':gen,'epsilon':eps,'exit_code':rc,'log':str(log),'status':'NOT COMPUTED for unfinished cases'})
    cout(pd.DataFrame(failures,columns=['dataset','generator','epsilon','exit_code','log','status']),OUT/'T3_nullsim/FAILURES.csv')
    run('phase9_t3_nullsim.py','T3_summarize',['--summarize'])
    run('phase9_t4_joint_v4.py','T4_run')
    run('phase9_t5_bench_v2.py','T5_run')
    run('phase9_figure_env_v2.py','figures_run')
    run('phase9_validate.py','validation_run')
    run('phase9_integrity.py','integrity_run')
    print('COMPUTATION_PIPELINE_FINISHED',flush=True)
    jout({'status':'ALL STAGES ATTEMPTED; see individual task statuses','master_seed':MASTER},OUT/'PIPELINE_STATUS.json')
    log=fresh(OUT/'report_publish.log')
    with log.open('x',encoding='utf-8') as handle: proc=subprocess.run([str(PY),'-I','-B',str(SCRIPTS/'phase9_report_v5.py')],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    print('PUBLICATION_EXIT',proc.returncode,log,flush=True)
if __name__=='__main__': main()
