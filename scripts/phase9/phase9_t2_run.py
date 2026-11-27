# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t2_run.py --project-root D:\myproject --seed 101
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
from phase9_exact_v2 import *
from phase5_defs import load_defs
from t2_attr_panel import sparse_predict
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import random,traceback,subprocess,argparse,os
from dp_tabaudit.generators import get_generator
import analysis_10e as AE
DEST=OUT/'T2_bigdata'; PY=ROOT/'venv_scratch_6i1/Scripts/python.exe'; FRACS=[0.,.001,.0025,.005,.01,.02]


def calibrate(Sm,Pm,Sn,Pn,meta):
    S=np.r_[Sm,Sn]; correct=S==np.r_[Pm,Pn]; member=np.arange(len(S))<len(Sm); observed=AE.balanced_accuracy_score(Sm,Pm)-AE.balanced_accuracy_score(Sn,Pn)
    row=dict(meta,advantage=float(observed),n_pred_classes=len(np.unique(np.r_[Pm,Pn])),n_classes_member=len(np.unique(Sm)),n_classes_nonmember=len(np.unique(Sn)))
    if len(np.unique(np.r_[Pm,Pn]))<2: return dict(row,status='NOT COMPUTED',reason='constant predictor quarantine')
    t0=time.perf_counter(); counts=profile(S,correct,member); d=distribution(counts); r=result(d,float(observed)); row.update(r,null_mean=d['mean'],null_sd=math.sqrt(d['variance']),normal_tau05=d['normal_tau05'],support_method=d['mode'],support_error_bound=d['error'],status='COMPUTED',reason='',calibration_seconds=time.perf_counter()-t0)
    if meta['n'] in [5000,100000]:
        derived=seed('T2_perm',meta['seed'],meta['f'],meta['n'],meta['instrument'],meta['target']); dr=hyper_mc(counts,2000,np.random.default_rng(derived)); row.update(check_B=2000,check_seed=derived,check_p=(1+np.count_nonzero((dr>observed)|np.isclose(dr,observed,atol=1e-12,rtol=0)))/2001,check_tau05=float(np.quantile(dr,.95)),permutation_check_method='exact sufficient-statistic reduction of within-class membership permutations')
    return row


def worker(s):
    info=readj(DEST/'DATA.json'); pool=readcsv(info['processed_path']); C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); folder=DEST/f'seed{s}'; folder.mkdir(exist_ok=True); timings=[]
    ids=np.arange(len(pool)); trids,teids=train_test_split(ids,test_size=1.-.7,stratify=pool.employed,random_state=s); training=pool.iloc[trids].sample(n=min(200000,len(trids)),random_state=s); M=len(training); trainids=training.index.to_numpy(); training=training.reset_index(drop=True); test=pool.iloc[teids].reset_index(drop=True)
    derived=seed('T2_eval',s); rng=np.random.default_rng(derived); mi=rng.permutation(M); ni=rng.permutation(len(test)); maximum=min(M,len(test)); sizes=[n for n in [1000,2500,5000,10000,25000,50000,100000] if n<=maximum]
    if maximum>max(sizes): sizes.append(maximum)
    if not (folder/'splits.npz').exists(): zout(folder/'splits.npz',training_source_ids=trainids,test_source_ids=teids,member_eval_order=mi,nonmember_eval_order=ni,derived_eval_seed=derived,split_seed=s)
    synthpath=folder/'synth.csv'
    if synthpath.exists(): clean=readcsv(synthpath)
    else:
        settings=readj(ROOT/'data/processed/acs_pums/meta.json'); random.seed(s); np.random.seed(s); model=get_generator('mst')(); t0=time.perf_counter()
        with threadpool_limits(limits=2): model.fit(training,meta=settings,epsilon=1.,delta=1e-5,seed=s); clean=model.sample(M)
        cout(clean,synthpath); jout(model.privacy_spent(),folder/'privacy_spent.json'); timings.append({'seed':s,'stage':'MST_fit_and_sample','seconds':time.perf_counter()-t0,'M':M,'maximum_eval_n_per_side':maximum}); print('FIT_DONE',s,timings[-1],flush=True)
    memo_elapsed=0.; allrows=[]
    for f in FRACS:
        nleak=round(f*M); nbase=M-nleak; base=clean.sample(n=nbase,replace=len(clean)<nbase,random_state=s); leak=training.sample(n=nleak,replace=M<nleak,random_state=s+9); syn=pd.concat([leak,base],ignore_index=True)
        for inst,target in [('attribute','DIS'),('memorization','DIS'),('memorization','AGEP')]:
            tag=f'{inst}_{target}_f{f}'; cp=folder/(tag+'.csv')
            if cp.exists(): allrows.extend(readcsv(cp).to_dict('records')); continue
            rows=[]; t0=time.perf_counter(); m=training.iloc[mi[:maximum]].reset_index(drop=True); n=test.iloc[ni[:maximum]].reset_index(drop=True)
            if inst=='attribute':
                ss=C['label_str'](syn,target); sm=C['label_str'](m,target); sn=C['label_str'](n,target); ps=C['profiles'](syn,C['q_for']('acs_pums',target)); pm=C['profiles'](m,C['q_for']('acs_pums',target)); pn=C['profiles'](n,C['q_for']('acs_pums',target)); lv={v:i for i,v in enumerate(pd.unique(np.r_[ss,sm,sn]))}; pv={v:i for i,v in enumerate(pd.unique(np.r_[ps,pm,pn]))}; ys=C['_code'](ss,lv); ym=C['_code'](sm,lv); yn=C['_code'](sn,lv)
                if len(np.unique(ys))<2:
                    rows=[{'seed':s,'f':f,'n':size,'instrument':inst,'target':target,'status':'NOT COMPUTED','reason':'degenerate synthetic label'} for size in sizes]
                else:
                    tab=sparse_predict(C['_code'](ps,pv),ys,len(pv),len(lv)); predm=tab[C['_code'](pm,pv)]; predn=tab[C['_code'](pn,pv)]
                    for size in sizes: rows.append(calibrate(ym[:size],predm[:size],yn[:size],predn[:size],{'seed':s,'f':f,'n':size,'instrument':inst,'target':target}))
            else:
                ym,drop=AE._resolve_attr(m,target); yn,_=AE._resolve_attr(n,target); ys,_=AE._resolve_attr(syn,target)
                if target=='AGEP': ym=np.digitize(m[target],[25,35,45,55,65]); yn=np.digitize(n[target],[25,35,45,55,65]); ys=np.digitize(syn[target],[25,35,45,55,65])
                feat=[c for c in m if c not in drop and c in n and c in syn and str(c).lower() not in {'target','target_bin','label','y'}]; Xm=m[feat].to_numpy(np.float32); Xn=n[feat].to_numpy(np.float32); Xs=syn[feat].to_numpy(np.float32); predictions_m=[]; predictions_n=[]; previous=0
                for size in sizes:
                    if memo_elapsed+(time.perf_counter()-t0)>=7200:
                        rows.append({'seed':s,'f':f,'n':size,'instrument':inst,'target':target,'status':'NOT COMPUTED','reason':'2h per-seed memorization scoring cap'}); continue
                    with threadpool_limits(limits=2):
                        predictions_m.extend(AE._brute_1nn_predict(Xs,ys,Xm[previous:size],batch=128)); predictions_n.extend(AE._brute_1nn_predict(Xs,ys,Xn[previous:size],batch=128))
                    previous=size; rows.append(calibrate(ym[:size],np.asarray(predictions_m),yn[:size],np.asarray(predictions_n),{'seed':s,'f':f,'n':size,'instrument':inst,'target':target}))
                    # Immutable cell checkpoint survives a later stage timeout.
                    jout(rows[-1],folder/f'{tag}_n{size}.json'); print('SCORE',s,f,inst,target,size,round(time.perf_counter()-t0,1),flush=True)
                if previous: zout(folder/(tag+'_predictions.npz'),S_member=ym[:previous],S_nonmember=yn[:previous],P_member=np.asarray(predictions_m),P_nonmember=np.asarray(predictions_n))
                memo_elapsed+=time.perf_counter()-t0
            elapsed=time.perf_counter()-t0; timings.append({'seed':s,'stage':'score_and_calibrate','instrument':inst,'target':target,'f':f,'seconds':elapsed,'calibration_seconds':sum(r.get('calibration_seconds',0) for r in rows),'M':M,'maximum_eval_n_per_side':maximum}); cout(pd.DataFrame(rows),cp); allrows.extend(rows); cout(pd.DataFrame(timings),folder/'timing_progress.csv'); print('GROUP_DONE',s,f,inst,target,elapsed,flush=True)
    cout(pd.DataFrame(allrows),folder/'cells.csv'); cout(pd.DataFrame(timings),folder/'timing.csv'); jout({'status':'COMPLETE','seed':s,'M':M,'max_n':maximum,'memo_elapsed':memo_elapsed,'master_seed':MASTER},folder/'DONE.json')


def main():
    start=time.time(); logs=DEST/'logs'; logs.mkdir(exist_ok=True); failures=[]
    for s in [101,202,303]:
        if (DEST/f'seed{s}/DONE.json').exists(): continue
        remaining=36000-(time.time()-start)-readj(DEST/'DATA.json')['data_prep_seconds']
        if remaining<=0: failures.append({'seed':s,'reason':'10h total compute cap','status':'NOT COMPUTED'}); continue
        log=fresh(logs/f'seed{s}.log')
        with log.open('x',encoding='utf-8') as out:
            try: proc=subprocess.run([str(PY),'-I','-B',str(Path(__file__).resolve()),'--seed',str(s)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,timeout=remaining,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)); rc=proc.returncode
            except subprocess.TimeoutExpired: rc=-1
        if rc: failures.append({'seed':s,'reason':f'Worker exit {rc}; {log}','status':'NOT COMPUTED'})
    cout(pd.DataFrame(failures,columns=['seed','reason','status']),DEST/'FAILURES.csv'); print('T2_WORKERS_FINISHED',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int); a=ap.parse_args()
    if a.seed: worker(a.seed)
    else: main()
