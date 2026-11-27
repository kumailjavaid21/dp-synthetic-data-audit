# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_c_parallel.py --project-root D:\myproject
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
import json
import subprocess
import time
from pathlib import Path
from phase7_common import *
from phase7_c import plan,evaluate,PY,DEST

def stop_tree(proc):
    subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

def main():
    cfg=plan(); failures=[]; elapsed_rows=[]; logs=DEST/'logs'; logs.mkdir(exist_ok=True)
    # This immutable checkpoint belongs to the first coordinator's still-running
    # worker. Do not launch a duplicate while changing only scheduling.
    external=('mst',.5,463524)
    for gen in cfg['generators']:
        todo=[]
        for eps in cfg['epsilon_values']:
            for s in cfg['new_split_seeds']:
                ck=DEST/'checkpoints'/f'{gen}_eps{eps}_seed{s}.json'
                if not ck.exists() and (gen,eps,s)!=external: todo.append((eps,s))
        active=[]; used=0.; cap=10800. if gen=='dp_aim' else float('inf'); halted=False
        while todo or active:
            used_now=used+sum(time.time()-a['start'] for a in active)
            if used_now>=cap:
                for a in active:
                    stop_tree(a['process']); a['log_handle'].close(); failures.append({'generator':gen,'epsilon':a['eps'],'seed':a['seed'],'status':'NOT COMPUTED','reason':'Aggregate AIM process-wall-time reached 3-hour cap'})
                for eps,s in todo: failures.append({'generator':gen,'epsilon':eps,'seed':s,'status':'NOT COMPUTED','reason':'Aggregate AIM 3-hour cap'})
                active=[]; todo=[]; break
            while todo and len(active)<3 and not halted:
                eps,s=todo.pop(0); path=fresh(logs/f'{gen}_eps{eps}_seed{s}.log'); fh=path.open('x',encoding='utf-8')
                proc=subprocess.Popen([str(PY),'-I','-B',str(ROOT/'scripts/v3_revision/phase7_c.py'),'--worker','--generator',gen,'--epsilon',str(eps),'--seed',str(s)],cwd=ROOT,stdout=fh,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                active.append({'process':proc,'start':time.time(),'eps':eps,'seed':s,'path':path,'log_handle':fh}); print('STARTED',gen,eps,s,'pid',proc.pid,flush=True)
            remaining=[]
            for a in active:
                code=a['process'].poll()
                if code is None:
                    if gen=='mst' and time.time()-a['start']>1800: stop_tree(a['process']); code=-1
                    else: remaining.append(a); continue
                wall=time.time()-a['start']; used+=wall; a['log_handle'].close(); elapsed_rows.append({'generator':gen,'epsilon':a['eps'],'seed':a['seed'],'process_wall_seconds':wall,'returncode':code})
                if code:
                    text=a['path'].read_text(encoding='utf-8',errors='replace'); reason=f'Worker failed; {a["path"]}'; failures.append({'generator':gen,'epsilon':a['eps'],'seed':a['seed'],'status':'NOT COMPUTED','reason':reason}); print('FAILED',gen,a['eps'],a['seed'],reason,flush=True)
                    if 'ModuleNotFoundError' in text or 'ImportError' in text:
                        halted=True
                        for eps,s in todo: failures.append({'generator':gen,'epsilon':eps,'seed':s,'status':'NOT COMPUTED','reason':'Dependency import failure; no installation permitted'})
                        todo=[]
                else: print('FINISHED',gen,a['eps'],a['seed'],'seconds',round(wall,1),flush=True)
            active=remaining; time.sleep(.5)
        if gen=='mst':
            ck=DEST/'checkpoints'/f'{external[0]}_eps{external[1]}_seed{external[2]}.json'; start=time.time()
            while not ck.exists() and time.time()-start<1800: time.sleep(1)
            if not ck.exists(): failures.append({'generator':'mst','epsilon':.5,'seed':463524,'status':'NOT COMPUTED','reason':'Earlier worker did not complete'})
        print('GENERATOR STAGE DONE',gen,'aggregate_worker_seconds',used,flush=True)
    cout(pd.DataFrame(failures,columns=['generator','epsilon','seed','status','reason']),DEST/'C_failures.csv'); cout(pd.DataFrame(elapsed_rows),DEST/'C_worker_times.csv'); evaluate()

if __name__=='__main__': main()
