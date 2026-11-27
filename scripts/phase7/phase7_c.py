# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_c.py --project-root D:\myproject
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
import argparse
import contextlib
import json
import random
import subprocess
import time
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from phase7_common import *
from phase7_instruments import C,score,joint_test,bootstrap
from dp_tabaudit.datasets import get_dataset

PY=ROOT/'venv_scratch_6i1/Scripts/python.exe'; DEST=OUT/'C_replicate'

def plan():
    path=DEST/'C_plan.json'
    if path.exists(): return json.loads(path.read_text())
    ds=get_dataset('uci_dropout'); pool=pd.concat([ds.load_train(),ds.load_test()],ignore_index=True)
    panel=pd.read_csv(ROOT/'outputs_v3/phase5/T2_attr_panel/T2_attr_panel_reproduced.csv'); panel=panel[panel.dataset=='uci_dropout']; primary=sorted(panel.seed.unique().tolist()); budgets=sorted(panel.epsilon.unique().tolist())
    rng=np.random.default_rng(seed('C_new_split_seed_selection')); chosen=[]
    while len(chosen)<5:
        s=int(rng.integers(100,1000000))
        if s not in primary+chosen: chosen.append(s)
    negative=json.loads((DEST/'NEGATIVE_CONTROL_PLAN.json').read_text())
    data={'master_seed':MASTER,'selection_seed':seed('C_new_split_seed_selection'),'new_split_seeds':chosen,'primary_seeds':primary,'epsilon_values':budgets,'generators':['mst','dp_aim'],'delta':1e-5,'negative_control':negative,'n_pool':len(pool),'test_size':.2,'utility_label':ds.label_col,'fresh_membership':True,'procedure':'Same sklearn train_test_split call as scripts/datasets/fetch_dataset_D.py, test_size=.2 and stratify=target_bin, with fresh seed; then reuse unchanged phase2c_C.splits on the new cached pools. Generate on the full new training pool, matching run_cell.py; evaluate its seeded member subsample versus the new test pool.','generator_seed':'same as fresh split seed, matching primary grid coupling; generator sample decoder keeps inherited fixed seed0','authorization_basis':'User requests independent membership-split replication; original sampling function alone does not redraw the fixed partition. The existing sampler itself is reused unchanged.'}
    jout(data,path); return data

def fresh_split(s):
    ds=get_dataset('uci_dropout'); pool=pd.concat([ds.load_train(),ds.load_test()],ignore_index=True)
    tr,te=train_test_split(pool,test_size=.2,random_state=int(s),stratify=pool[ds.label_col]); tr_ids=tr.index.to_numpy(); te_ids=te.index.to_numpy(); tr=tr.reset_index(drop=True); te=te.reset_index(drop=True)
    C['_cache']['uci_dropout']=(tr,te); m,n=C['splits']('uci_dropout',int(s)); mi=tr.sample(n=len(m),random_state=int(s)).index.to_numpy(); ni=te.sample(n=len(n),random_state=int(s)).index.to_numpy()
    return ds,tr,te,m,n,tr_ids,te_ids,mi,ni

def worker(gen,eps,s):
    from dp_tabaudit.generators import get_generator
    cfg=plan(); ds,tr,te,m,n,tr_ids,te_ids,mi,ni=fresh_split(s)
    rel=OUT/'releases'/gen/f'eps{eps}'/f'seed{s}'; rel.mkdir(parents=True,exist_ok=True)
    done=DEST/'checkpoints'/f'{gen}_eps{eps}_seed{s}.json'; done.parent.mkdir(exist_ok=True)
    if done.exists(): print('Already complete',done,flush=True); return
    random.seed(s); np.random.seed(s); settings=dict(ds.meta()); settings.setdefault('label_col',ds.label_col); settings.setdefault('sensitive_cols',list(ds.sensitive_cols)); model=get_generator(gen)(); t0=time.time()
    with threadpool_limits(limits=2): model.fit(tr,meta=settings,epsilon=float(eps),delta=float(cfg['delta']),seed=int(s)); synth=model.sample(len(tr))
    fit_wall=time.time()-t0; ledger=model.privacy_spent(); synth_path=fresh(rel/'synth.csv'); ledger_path=fresh(rel/'privacy_spent.json')
    with synth_path.open('x',encoding='utf-8',newline='') as f: synth.to_csv(f,index=False)
    jout(ledger,ledger_path)
    splitpath=DEST/'splits'/f'seed{s}.npz'; splitpath.parent.mkdir(exist_ok=True)
    if not splitpath.exists(): zout(splitpath,member_pool_record_ids=tr_ids,nonmember_pool_record_ids=te_ids,evaluation_member_ids=tr_ids[mi],evaluation_nonmember_ids=te_ids[ni],split_seed=s)
    instruments=[('attribute','Nacionality'),('attribute',cfg['negative_control']['target'])] if gen=='mst' else [('memorization','Nacionality')]
    result=[]; cache=DEST/'perrecord'; cache.mkdir(exist_ok=True)
    for inst,target in instruments:
        a=score(synth,m,n,target,inst,s); cell_id=f'new_{inst}_{gen}_{target}_eps{eps}_seed{s}'; cache_path=fresh(cache/(cell_id+'.npz')); zout(cache_path,**a)
        row={'instrument':inst,'generator':gen,'target':target,'epsilon':float(eps),'seed':int(s),'cell_id':cell_id,'status':a['status'],'observed':a.get('observed',np.nan),'semantic_observed':a.get('semantic_observed',np.nan),'n_members':len(m),'n_nonmembers':len(n),'n_training_pool':len(tr),'n_test_pool':len(te),'n_synth':len(synth),'synth_path':str(synth_path),'ledger_path':str(ledger_path),'cache_path':str(cache_path),'fit_wall_seconds':fit_wall,'n_synth_classes':a.get('n_synth_classes',1),'n_pred_classes':a.get('n_pred_classes',1),'n_false_coded_matches':a.get('n_false_coded_matches',0)}; result.append(row)
    jout({'generator':gen,'epsilon':eps,'seed':s,'fit_wall_seconds':fit_wall,'cells':result},done); print('COMPLETE',gen,eps,s,'fit_seconds',fit_wall,'cells',result,flush=True)

def execute():
    cfg=plan(); logs=DEST/'logs'; logs.mkdir(exist_ok=True); failures=[]; aim_elapsed=0.
    for gen in cfg['generators']:
        for eps in cfg['epsilon_values']:
            for s in cfg['new_split_seeds']:
                checkpoint=DEST/'checkpoints'/f'{gen}_eps{eps}_seed{s}.json'
                if checkpoint.exists():
                    if gen=='dp_aim': aim_elapsed+=float(json.loads(checkpoint.read_text())['fit_wall_seconds'])
                    continue
                if gen=='dp_aim' and aim_elapsed>=3*60*60:
                    failures.append({'generator':gen,'epsilon':eps,'seed':s,'reason':'AIM total 3-hour cap exceeded','status':'NOT COMPUTED'}); continue
                logfile=fresh(logs/f'{gen}_eps{eps}_seed{s}.log'); started=time.time(); timeout=max(1,3*60*60-aim_elapsed) if gen=='dp_aim' else 1800
                with logfile.open('x',encoding='utf-8') as out:
                    try:
                        proc=subprocess.run([str(PY),'-I','-B',str(Path(__file__).resolve()),'--worker','--generator',gen,'--epsilon',str(eps),'--seed',str(s)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,timeout=timeout,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                        code=proc.returncode
                    except subprocess.TimeoutExpired: code=-1
                elapsed=time.time()-started
                if gen=='dp_aim': aim_elapsed+=elapsed
                if code!=0:
                    failures.append({'generator':gen,'epsilon':eps,'seed':s,'reason':f'Worker exit {code}; see {logfile}','status':'NOT COMPUTED'}); print('FAILED',gen,eps,s,logfile,flush=True)
                    # Missing/incompatible dependencies are a stop condition for
                    # this generator; never install or patch the package.
                    txt=logfile.read_text(encoding='utf-8',errors='replace')
                    if any(x in txt for x in ['ModuleNotFoundError','ImportError']):
                        jout({'status':'NOT COMPUTED','generator':gen,'reason':txt[-5000:]},DEST/f'C_{gen}_dependency_failure.json'); break
                else: print('FINISHED RELEASE',gen,eps,s,'wall',elapsed,flush=True)
            else: continue
            if failures and failures[-1]['generator']==gen: break
    cout(pd.DataFrame(failures,columns=['generator','epsilon','seed','reason','status']),DEST/'C_failures.csv'); evaluate()

def evaluate():
    cfg=plan(); rows=[]
    for p in sorted((DEST/'checkpoints').glob('*.json')): rows.extend(json.loads(p.read_text())['cells'])
    df=pd.DataFrame(rows); cout(df,DEST/'C_new_seed_cells.csv'); tests=[]; seedrecords=[]; primary=json.loads((OUT/'B_reproduce/PRIMARY_ITEMS.json').read_text())
    if len(df):
        for (inst,gen,target),g in df.groupby(['instrument','generator','target']):
            valid=g[g.status=='evaluated']; items=valid.to_dict('records')
            if not len(items): tests.append({'instrument':inst,'generator':gen,'target':target,'status':'NOT COMPUTED','reason':'All newly generated cells quarantined'}); continue
            rr,null,_,seeds=joint_test(items,B=20000,stream='C_replication'); seedrecords.extend(seeds); rr.update(instrument=inst,generator=gen,target=target,status='COMPUTED',n_planned_cells=len(cfg['epsilon_values'])*len(cfg['new_split_seeds']),n_new_seed_clusters=valid.seed.nunique(),significant_005=rr['p_hat']<=.05,correction='none: one pre-specified replication test for this configuration',partial_generation=len(g)<25)
            ci,bootnew=bootstrap(items,f'C_new_{inst}_{target}'); rr.update({'new_'+k:v for k,v in ci.items()})
            if target=='Nacionality':
                oldci,bootold=bootstrap(primary[inst],f'C_old_comparison_{inst}'); rr.update({'original_'+k:v for k,v in oldci.items()}); diff=bootnew-bootold; rr['difference_new_minus_original']=ci['mean']-oldci['mean']; rr['difference_ci95_low']=float(np.quantile(diff,.025)); rr['difference_ci95_high']=float(np.quantile(diff,.975)); rr['same_sign']=bool(np.sign(ci['mean'])==np.sign(oldci['mean'])); rr['verdict']='REPLICATES' if rr['significant_005'] and rr['same_sign'] else 'DOES NOT REPLICATE' if not rr['significant_005'] else 'NOT COMPUTED'; rr['verdict_note']='Opposite-sign significant effect' if rr['verdict']=='NOT COMPUTED' else ''
            else: rr['role']='pre-specified negative check, target selected from old T3 p nearest 0.5'
            zout(DEST/f'C_null_{inst}_{target}.npz',draws=null,observed=rr['T_obs']); tests.append(rr)
    present={(r.get('instrument'),r.get('generator'),r.get('target')) for r in tests}
    for inst,gen,target in [('attribute','mst','Nacionality'),('memorization','dp_aim','Nacionality'),('attribute','mst',cfg['negative_control']['target'])]:
        if (inst,gen,target) not in present: tests.append({'instrument':inst,'generator':gen,'target':target,'status':'NOT COMPUTED','verdict':'NOT COMPUTED','reason':'No completed evaluated releases; see generation failure logs'})
    cout(pd.DataFrame(tests),DEST/'C_replication_tests.csv'); cout(pd.DataFrame(seedrecords),DEST/'C_permutation_seeds.csv'); print('C COMPLETE',tests,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--worker',action='store_true'); ap.add_argument('--generator'); ap.add_argument('--epsilon',type=float); ap.add_argument('--seed',type=int); ap.add_argument('--evaluate-only',action='store_true'); args=ap.parse_args()
    if args.worker: worker(args.generator,args.epsilon,args.seed)
    elif args.evaluate_only: evaluate()
    else: execute()
