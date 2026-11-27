# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t3_cases_v2.py --project-root D:\myproject --dataset acs_pums --generator mst --epsilon 1.0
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
from phase9_exact_v3 import distribution,result,parameters
from phase9_design import categories,design_draws
from phase5_defs import load_defs
from t2_attr_panel import sparse_predict
from threadpoolctl import threadpool_limits
from scipy.stats import beta
import analysis_10e as AE
import argparse,subprocess,traceback
DEST=OUT/'T3_nullsim'; SEEDS=[11,22,33,44,55]; R=2000; B=999


def prepare(ds,gen,eps):
    cp=DEST/'outcomes'/f'{ds}_{gen}_eps{eps}.npz'; cp.parent.mkdir(exist_ok=True)
    if cp.exists(): return cp
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); test=readcsv(ROOT/f'data/processed/{ds}/test.csv'); targets=C['SENS'][ds]; data={}; provenance=[]
    for target in targets:
        S=C['label_str'](test,target); data['S_'+target]=S; attribute=[]; memory=[]
        for s in SEEDS:
            sp=ROOT/f'outputs_v2/grid/{ds}/{gen}/eps{eps}/seed{s}/synth.csv'; syn=readcsv(sp); ss=C['label_str'](syn,target); ps=C['profiles'](syn,C['q_for'](ds,target)); pt=C['profiles'](test,C['q_for'](ds,target)); lv={v:i for i,v in enumerate(pd.unique(np.r_[ss,S]))}; pv={v:i for i,v in enumerate(pd.unique(np.r_[ps,pt]))}; ys=C['_code'](ss,lv); yt=C['_code'](S,lv); tab=sparse_predict(C['_code'](ps,pv),ys,len(pv),len(lv)); pa=tab[C['_code'](pt,pv)]; attribute.append(pa==yt)
            ym,drop=AE._resolve_attr(test,target); ys,_=AE._resolve_attr(syn,target); features=[c for c in test if c not in drop and c in syn and str(c).lower() not in {'target','target_bin','label','y'}]; Xs=syn[features].to_numpy(np.float32)
            if len(Xs)>5000:
                ix=np.random.default_rng(s).choice(len(Xs),5000,replace=False); Xs=Xs[ix]; ys=ys[ix]
            with threadpool_limits(limits=2): pm=AE._brute_1nn_predict(Xs,ys,test[features].to_numpy(np.float32))
            memory.append(pm==ym); provenance.append({'dataset':ds,'generator':gen,'epsilon':eps,'seed':s,'target':target,'synth_path':str(sp),'n_test_records':len(test),'n_synth_attack_rows':len(Xs)})
        data['attribute_'+target]=np.asarray(attribute,bool).T; data['memorization_'+target]=np.asarray(memory,bool).T
    zout(cp,**data); cout(pd.DataFrame(provenance),cp.with_suffix('.csv')); print('T3_OUTCOMES',ds,gen,eps,flush=True); return cp


def exact_p(counts,observed):
    if sum(r['hi']>r['lo'] for r in parameters(counts))<=2:
        d={'counts':counts,'pmf':np.array([1.]),'x0':0.,'step':1.,'error':0.,'mode':'tail only'}
    else: d=distribution(counts)
    return result(d,float(observed))['p_upper']


def one(ds,gen,eps,target,inst,design,h,cp):
    tag=f'{ds}_{gen}_{eps}_{inst}_{target}_{design}_h{h}'; ck=DEST/'checkpoints'; ck.mkdir(exist_ok=True); path=ck/(tag+'.npz')
    if path.exists() and path.with_suffix('.json').exists():
        try: readj(path.with_suffix('.json')); return
        except Exception: pass
    if path.exists(): path=fresh(path)
    a=arrays(cp,['S_'+target,inst+'_'+target]); colors,classes,hits,labels=categories(a['S_'+target],a[inst+'_'+target]); derived=seed('T3_observed',tag); rng=np.random.default_rng(derived); adv,nm,nn,cm,cn=design_draws(colors,classes,hits,h,design,R,rng,return_counts=True); observed=adv.mean(1); ps=np.ones((R,5)); null=np.zeros((R,B)); nullseed=seed('T3_independent_permutations',tag); rng=np.random.default_rng(nullseed)
    started=time.perf_counter()
    for j in range(5):
        km=(nm[:,j,:]>0).sum(1); kn=(nn[:,j,:]>0).sum(1)
        for k in range(len(labels)):
            N=nm[:,j,k]+nn[:,j,k]; C=cm[:,j,k]+cn[:,j,k]; m=nm[:,j,k]; n=nn[:,j,k]; active=N>0; draw=np.zeros((R,B))
            if active.any(): draw[active]=rng.hypergeometric(C[active,None],(N-C)[active,None],m[active,None],size=(active.sum(),B))
            am=np.divide(1.,km*m,out=np.zeros(R),where=m>0); an=np.divide(1.,kn*n,out=np.zeros(R),where=n>0); null+=((am+an)[:,None]*draw-(C*an)[:,None])/5
        for r in range(R):
            N=nm[r,j,:]+nn[r,j,:]; counts=np.array([[N[k],cm[r,j,k]+cn[r,j,k],nm[r,j,k]] for k in range(len(labels)) if N[k]>0]); ps[r,j]=exact_p(counts,adv[r,j])
    p_independent=(1+np.sum((null>observed[:,None])|np.isclose(null,observed[:,None],atol=1e-12,rtol=0),axis=1))/(B+1); am2=np.minimum(1.,2*ps.mean(1)); bonf=np.minimum(1.,5*ps.min(1)); del null
    # Fresh B draws for every replicate; sufficient category counts implement
    # the actual record design exactly, retaining across-release correlations.
    jointseed=seed('T3_joint_design',tag); rng=np.random.default_rng(jointseed); joint=np.empty(R)
    for lo in range(0,R,10):
        count=min(10,R-lo); simulations=design_draws(colors,classes,hits,h,design,count*B,rng).reshape(count,B); obs=observed[lo:lo+count,None]; joint[lo:lo+count]=(1+np.sum((simulations>obs)|np.isclose(simulations,obs,atol=1e-12,rtol=0),axis=1))/(B+1)
    zout(path,p_independent=p_independent,p_AM2=am2,p_Bonf=bonf,p_joint=joint,p_seed=ps,observed=observed,seed_advantages=adv,observed_seed=derived,independent_permutation_seed=nullseed,joint_seed=jointseed,R=R,B=B,elapsed_seconds=time.perf_counter()-started)
    jout({'dataset':ds,'generator':gen,'epsilon':eps,'instrument':inst,'target':target,'design':design,'h':h,'checkpoint':str(path),'R':R,'B':B,'master_seed':MASTER,'observed_seed':derived,'independent_permutation_seed':nullseed,'joint_seed':jointseed,'n_population_records':int(colors.sum()),'overlap_pool_size':3*h if design=='overlapping' else None,'expected_pairwise_heldout_jaccard':.2 if design=='overlapping' else (1. if design.startswith('shared') else 0.),'elapsed_seconds':time.perf_counter()-started,'null_definition':'Both fake sides are randomized samples of the original test pool. No release trained on any pool record. Null expected advantage is zero; individual realized advantages need not be zero.'},path.with_suffix('.json')); print('T3_CASE',tag,'seconds',round(time.perf_counter()-started,1),flush=True)


def summarize():
    rates=[]; qq=[]
    for p in (DEST/'checkpoints').glob('*.json'):
        
        try: metadata=readj(p)
        except Exception: continue
        a=arrays(metadata['checkpoint']); base={k:metadata[k] for k in ['dataset','generator','epsilon','instrument','target','design','h']}
        for method,key in [('independent_seed_mean','p_independent'),('AM2','p_AM2'),('Bonferroni','p_Bonf'),('joint_design','p_joint')]:
            values=a[key]
            for alpha in [.05,.01]:
                rejects=int((values<=alpha).sum()); low=float(beta.ppf(.025,rejects,R-rejects+1)) if rejects else 0.; high=float(beta.ppf(.975,rejects+1,R-rejects)) if rejects<R else 1.
                rates.append(dict(base,method=method,alpha=alpha,R=R,n_reject=rejects,rejection_rate=rejects/R,CP95_low=low,CP95_high=high,gate_limit=alpha+2*math.sqrt(alpha*(1-alpha)/R),gate_pass=rejects/R<=alpha+2*math.sqrt(alpha*(1-alpha)/R)))
            for q in [.001,.005,.01,.025,.05,.1,.25,.5,.75,.9,.95,.99]: qq.append(dict(base,method=method,uniform_quantile=q,empirical_p_quantile=float(np.quantile(values,q)),fraction_p_le_q=float((values<=q).mean())))
    rates=pd.DataFrame(rates); cout(rates,DEST/'T3_rejection_rates.csv'); cout(pd.DataFrame(qq),DEST/'T3_pvalue_qq.csv'); mout('# T9.3 null simulation\n\nAll record outcomes come from the original test pools, which no primary release trained on. Fake sides have equal size; shared and overlapping records preserve actual prediction heterogeneity. Targets and both instruments follow the primary grid. Marginal seed p-values use the T9.1 conditional hypergeometric calculation (conservative p_upper where a fine support grid is needed); independent-mean and joint-design tests use B=999 with independent reference draws for every replicate. Joint design draws use exact multivariate-hypergeometric category sampling, which is sufficient for the actual record sampling design. R=2000 per factorial case.\n\nSource: T3_rejection_rates.csv, T3_pvalue_qq.csv, checkpoint metadata and cached test-pool outcomes. Clopper-Pearson intervals describe each method/case rejection probability, without treating different methods/cases as independent. The joint gate uses alpha+2*sqrt(alpha*(1-alpha)/2000), prespecified before inspecting results.\n\n'+table(rates)+'\n',DEST/'T3_summary.md'); print('T3_SUMMARIZED',len(rates),flush=True)


def main(dataset=None):
    for ds in ([dataset] if dataset else ['acs_pums','uci_adult']):
        for gen in ['mst','dp_ctgan']:
            for eps in [1.,5.]:
                try: cp=prepare(ds,gen,eps)
                except Exception as e:
                    jout({'status':'NOT COMPUTED','dataset':ds,'generator':gen,'epsilon':eps,'reason':str(e),'traceback':traceback.format_exc()},DEST/f'FAILURE_{ds}_{gen}_{eps}.json'); continue
                a=arrays(cp); targets=[k[2:] for k in a if k.startswith('S_')]
                for target in targets:
                    for inst in ['attribute','memorization']:
                        for design,h in [('shared90',90),('shared885',885),('overlapping',885),('independent',885)]: one(ds,gen,eps,target,inst,design,h,cp)
    if not dataset: summarize()
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset',required=True); ap.add_argument('--generator',required=True); ap.add_argument('--epsilon',required=True,type=float); args=ap.parse_args()
    cp=prepare(args.dataset,args.generator,args.epsilon); a=arrays(cp)
    for target in [k[2:] for k in a if k.startswith('S_')]:
        for inst in ['attribute','memorization']:
            for design,h in [('shared90',90),('shared885',885),('overlapping',885),('independent',885)]: one(args.dataset,args.generator,args.epsilon,target,inst,design,h,cp)
    print('T3_SHARD_COMPLETE',args.dataset,args.generator,args.epsilon,flush=True)
