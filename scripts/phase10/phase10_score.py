# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_score.py --project-root D:\myproject --seed 101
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
import phase9_exact_v2 as exact
from phase5_defs import load_defs
from t2_attr_panel import sparse_predict
from threadpoolctl import threadpool_limits
import analysis_10e as AE
import argparse,traceback


def predict(X_syn,y_syn,X_query,deadline,batch=128):
    # Original analysis_10e._brute_1nn_predict equations, order, float32
    # arithmetic and first-index tie rule; only a deadline check is added.
    n_q=X_query.shape[0]; preds=np.empty(n_q,dtype=y_syn.dtype); syn_sq=(X_syn*X_syn).sum(axis=1)
    for i in range(0,n_q,batch):
        if time.time()>=deadline: raise TimeoutError('Global four-hour scoring budget reached')
        j=min(i+batch,n_q); q=X_query[i:j]; q_sq=(q*q).sum(axis=1,keepdims=True); dist=q_sq+syn_sq[None,:]-2*(q@X_syn.T); preds[i:j]=y_syn[np.argmin(dist,axis=1)]
    return preds


def calibrate(ym,pm,yn,pn,meta):
    started=time.perf_counter(); S=np.r_[ym,yn]; P=np.r_[pm,pn]; correct=S==P; member=np.arange(len(S))<len(ym); observed=AE.balanced_accuracy_score(ym,pm)-AE.balanced_accuracy_score(yn,pn)
    row=dict(meta,advantage=float(observed),n_pred_classes=int(len(np.unique(P))),n_classes_member=int(len(np.unique(ym))),n_classes_nonmember=int(len(np.unique(yn))),master_seed=MASTER)
    if len(np.unique(P))<2: return dict(row,status='NOT COMPUTED',reason='constant predictor quarantine')
    counts=exact.profile(S,correct,member); d=exact.distribution(counts); r=exact.result(d,float(observed)); row.update(r,null_mean=d['mean'],null_sd=math.sqrt(d['variance']),normal_tau05=d['normal_tau05'],support_method=d['mode'],support_error_bound=d['error'],status='COMPUTED',reason='',calibration_seconds=time.perf_counter()-started)
    return row


def labels_features(target,syn,m,n):
    ym,drop=AE._resolve_attr(m,target); yn,_=AE._resolve_attr(n,target); ys,_=AE._resolve_attr(syn,target)
    if target=='AGEP': ym=np.digitize(m[target],[25,35,45,55,65]); yn=np.digitize(n[target],[25,35,45,55,65]); ys=np.digitize(syn[target],[25,35,45,55,65])
    features=[c for c in m if c not in drop and c in n and c in syn and str(c).lower() not in {'target','target_bin','label','y'}]
    return ym,yn,ys,m[features].to_numpy(np.float32),n[features].to_numpy(np.float32),syn[features].to_numpy(np.float32)


def attribute(C,target,syn,m,n):
    ss=C['label_str'](syn,target); sm=C['label_str'](m,target); sn=C['label_str'](n,target); ps=C['profiles'](syn,C['q_for']('acs_pums',target)); pm=C['profiles'](m,C['q_for']('acs_pums',target)); pn=C['profiles'](n,C['q_for']('acs_pums',target)); lv={v:i for i,v in enumerate(pd.unique(np.r_[ss,sm,sn]))}; pv={v:i for i,v in enumerate(pd.unique(np.r_[ps,pm,pn]))}; ys=C['_code'](ss,lv)
    if len(np.unique(ys))<2: return None
    tab=sparse_predict(C['_code'](ps,pv),ys,len(pv),len(lv)); return C['_code'](sm,lv),tab[C['_code'](pm,pv)],C['_code'](sn,lv),tab[C['_code'](pn,pv)]


def spike(clean,training,s,f):
    N=len(training); nleak=round(f*N); base=clean.sample(n=N-nleak,replace=len(clean)<N-nleak,random_state=s); leak=training.sample(n=nleak,replace=N<nleak,random_state=s+9); return pd.concat([leak,base],ignore_index=True)


def worker(s):
    started=time.time(); folder=OUT/f'seed{s}'; folder.mkdir(exist_ok=True); ck=folder/'cells'; ck.mkdir(exist_ok=True); deadline=readj(OUT/'START.json')['scoring_deadline_unix']; info=readj(OLD/'T2_bigdata/DATA.json'); pool=readcsv(info['processed_path']); saved=arrays(OLD/f'T2_bigdata/seed{s}/splits.npz'); training=pool.iloc[saved['training_source_ids']].reset_index(drop=True); test=pool.iloc[saved['test_source_ids']].reset_index(drop=True); mi=saved['member_eval_order']; ni=saved['nonmember_eval_order']; maximum=max(SIZES); m=training.iloc[mi[:maximum]].reset_index(drop=True); n=test.iloc[ni[:maximum]].reset_index(drop=True); clean=readcsv(OLD/f'T2_bigdata/seed{s}/synth.csv'); C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); old=readcsv(OLD_CELLS); old=old[old.seed==s]; timings=[]; reproduction=[]
    assert len(training)==len(clean)==200000 and len(test)==maximum
    # Reproduce the old f=.02 cell and, for memorization, its saved predictions.
    oldsyn=spike(clean,training,s,.02)
    for inst,target in PAIRS:
        if inst=='attribute': ym,pm,yn,pn=attribute(C,target,oldsyn,m,n); pm=pm[:1000]; pn=pn[:1000]
        else:
            ym,yn,ys,Xm,Xn,Xs=labels_features(target,oldsyn,m,n)
            with threadpool_limits(limits=2): pm=predict(Xs,ys,Xm[:1000],deadline); pn=predict(Xs,ys,Xn[:1000],deadline)
            previous=arrays(OLD/f'T2_bigdata/seed{s}/{inst}_{target}_f0.02_predictions.npz'); assert np.array_equal(pm,previous['P_member'][:1000]) and np.array_equal(pn,previous['P_nonmember'][:1000])
        got=calibrate(ym[:1000],pm,yn[:1000],pn,{'seed':s,'f':.02,'n':1000,'instrument':inst,'target':target}); ref=old[(old.f==.02)&(old.n==1000)&(old.instrument==inst)&(old.target==target)].iloc[0]; errors={key:abs(got[key]-ref[key]) for key in ['advantage','p_upper','tau05','null_mean']}; assert max(errors.values())<1e-12,errors; reproduction.append(dict(instrument=inst,target=target,**errors))
    jout({'seed':s,'all_checks_passed':True,'checks':reproduction,'reused_split':str(OLD/f'T2_bigdata/seed{s}/splits.npz'),'M':len(training),'N_nonmember_pool':len(test),'nested_order_reused':True,'spike_base_seed':s,'spike_leak_seed':s+9,'master_seed':MASTER},folder/'REPRODUCTION.json'); del oldsyn
    # Global priority: attribute/DIS, then memorization/AGEP, then memorization/DIS.
    for inst,target in PAIRS:
        for f in FRACS:
            tag=f'{inst}_{target}_f{f}'; groupstart=time.perf_counter(); syn=spike(clean,training,s,f); previous_n=0; pm=np.empty(0,int); pn=np.empty(0,int)
            if inst=='attribute': values=attribute(C,target,syn,m,n)
            else: ym,yn,ys,Xm,Xn,Xs=labels_features(target,syn,m,n)
            for size in SIZES:
                cp=ck/f'{tag}_n{size}.json'; npz=ck/f'{tag}_n{size}.npz'
                if cp.exists() and npz.exists():
                    a=arrays(npz); pm=a['P_member']; pn=a['P_nonmember']; previous_n=size; continue
                if time.time()>=deadline: break
                try:
                    if inst=='attribute':
                        if values is None: raise ValueError('degenerate synthetic label')
                        ym,am,yn,an=values; pm=am[:size]; pn=an[:size]
                    else:
                        with threadpool_limits(limits=2): pm=np.r_[pm,predict(Xs,ys,Xm[previous_n:size],deadline)]; pn=np.r_[pn,predict(Xs,ys,Xn[previous_n:size],deadline)]
                    row=calibrate(ym[:size],pm,yn[:size],pn,{'seed':s,'f':f,'n':size,'instrument':inst,'target':target}); row.update(source_phase='phase10',spike_base_seed=s,spike_leak_seed=s+9,source_clean_release=str(OLD/f'T2_bigdata/seed{s}/synth.csv'),source_split=str(OLD/f'T2_bigdata/seed{s}/splits.npz'))
                    zout(npz,S_member=ym[:size],S_nonmember=yn[:size],P_member=pm,P_nonmember=pn); jout(row,cp); previous_n=size; print('CELL',s,inst,target,f,size,round(time.perf_counter()-groupstart,1),flush=True)
                except TimeoutError: break
            timings.append({'seed':s,'instrument':inst,'target':target,'f':f,'score_and_calibration_seconds':time.perf_counter()-groupstart,'largest_completed_n':previous_n}); cout(pd.DataFrame(timings),folder/'TIMING.csv')
    jout({'status':'WORKER FINISHED','seed':s,'elapsed_seconds':time.time()-started,'deadline_reached':time.time()>=deadline,'MST_fits':0,'master_seed':MASTER},folder/'DONE.json'); print('DONE',s,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,required=True); args=ap.parse_args()
    try: worker(args.seed)
    except Exception as e: jout({'seed':args.seed,'status':'NOT COMPUTED for unfinished cells','reason':str(e),'traceback':traceback.format_exc()},OUT/f'FAILED_seed{args.seed}.json'); raise
