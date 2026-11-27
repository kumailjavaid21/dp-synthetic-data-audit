# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/support/t4_evaluate.py --project-root D:\myproject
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
import warnings
warnings.filterwarnings('ignore')
import ast
import math
import json
import functools
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from phase5_common import ROOT,OUT,MASTER,seed,csvout,jsonout,npzout
from phase5_defs import load_defs,COPIES
from t2_attr_panel import sparse_predict
from dp_tabaudit.datasets import get_dataset

DEST=OUT/'T4_unsafe_v2'; CK=DEST/'evaluation_checkpoints'

def assertion_fn():
    # Copy only pure numerical definitions, avoiding matplotlib initialization.
    p=ROOT/'third_party/private-pgm/mechanisms/cdp2adp.py'; tree=ast.parse(p.read_text()); env={'math':math}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef)]; exec(compile(tree,str(p),'exec'),env)
    env['cdp_eps']=functools.lru_cache(None)(env['cdp_eps']); env['np']=np; env['EPS_MAX']=10.
    p=COPIES/'broken_gen.py'; tree=ast.parse(p.read_text(encoding='utf-8')); tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='assertions']; exec(compile(tree,str(p),'exec'),env)
    return env['assertions']

def null(c,B,rng):
    ym,pm,yn,pn=c; S=np.r_[ym,yn]; correct=np.r_[pm,pn]==S; member=np.arange(len(S))<len(ym)
    dr=np.zeros(B); obs=0.; cm=np.unique(ym); cn=np.unique(yn)
    for cl in np.unique(S):
        ix=S==cl; n=int(ix.sum()); k=int(correct[ix].sum()); nm=int(member[ix].sum()); nn=n-nm
        h=rng.hypergeometric(k,n-k,nm,size=B); a=int(correct[ix & member].sum())
        if nm: dr+=h/nm/len(cm); obs+=a/nm/len(cm)
        if nn: dr-=(k-h)/nn/len(cn); obs-=(k-a)/nn/len(cn)
    return obs,dr

def attr(C,ds,spec,syn,tr,te):
    ss=C['label_str'](syn,spec); sm=C['label_str'](tr,spec); sn=C['label_str'](te,spec)
    if any(v is None for v in [ss,sm,sn]): return None
    lv={v:i for i,v in enumerate(pd.unique(np.r_[ss,sm,sn]))}
    ys=C['_code'](ss,lv); ym=C['_code'](sm,lv); yn=C['_code'](sn,lv)
    if len(np.unique(ys))<2: return None
    qi=C['q_for'](ds,spec); ps=C['profiles'](syn,qi); pm=C['profiles'](tr,qi); pn=C['profiles'](te,qi)
    pv={v:i for i,v in enumerate(pd.unique(np.r_[ps,pm,pn]))}
    tab=sparse_predict(C['_code'](ps,pv),ys,len(pv),len(lv))
    return ym,tab[C['_code'](pm,pv)],yn,tab[C['_code'](pn,pv)]

def mem(AE,ds,spec,syn,tr,te,s):
    # Adapted from preserved broken_eval.mem_cell, aligned to primary panel:
    # same drop-label set and synthetic subsampling seed as phase2_A.cell.
    ym,drop=AE._resolve_attr(tr,spec); yn,_=AE._resolve_attr(te,spec); ys,_=AE._resolve_attr(syn,spec)
    if len(np.unique(ys))<2: return None
    feat=[c for c in tr if c not in drop and c in syn and c in te and str(c).lower() not in {'target','target_bin','label','y'}]
    Xm=tr[feat].to_numpy(np.float32); Xn=te[feat].to_numpy(np.float32); Xs=syn[feat].to_numpy(np.float32)
    if len(Xs)>5000:
        ix=np.random.default_rng(s).choice(len(Xs),5000,replace=False); Xs=Xs[ix]; ys=ys[ix]
    return ym,AE._brute_1nn_predict(Xs,ys,Xm),yn,AE._brute_1nn_predict(Xs,ys,Xn)

def main():
    import analysis_10e as AE
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----')
    # Only the utility function is copied; no original top-level evaluation runs.
    p=COPIES/'broken_eval.py'; tree=ast.parse(p.read_text(encoding='utf-8')); tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='utility']
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    env=locals().copy(); env.update({'np':np,'pd':pd}); exec(compile(tree,str(p),'exec'),env); utility=env['utility']
    assertions=assertion_fn(); CK.mkdir(exist_ok=True)
    releases=pd.read_csv(DEST/'T4_release_inventory.csv').to_dict('records')
    old=pd.read_csv(ROOT/'outputs_v3/phase4/broken_assertions.csv')
    for r in old[old.variant.str.startswith('control')].to_dict('records'):
        releases.append({**r,'mode':'control','fraction':0.,'epsilon':r['reported_epsilon'],'label_col':get_dataset(r['dataset']).label_col})
    rows=[]
    for r in releases:
        ds=r['dataset']; s=int(r['seed']); mode=r['mode']; f=float(r['fraction']); eps=r.get('reported_epsilon',1.)
        tag=f'{mode}_f{f:.2f}_{ds}_eps{eps}_seed{s}'; ck=CK/(tag+'.json')
        if ck.exists(): rows.append(json.loads(ck.read_text())); continue
        syn=pd.read_csv(r['synth_path']); tr,te=C['splits'](ds,s)
        result={k:r[k] for k in ['mode','fraction','dataset','seed']}; result['epsilon']=eps; result['derived_seed']=seed('T4_eval',tag); result.update(assertions(r))
        for inst,fn in [('mem',lambda a:mem(AE,ds,a,syn,tr,te,s)),('attr',lambda a:attr(C,ds,a,syn,tr,te))]:
            advs=[]; draws=[]; attrs=[]
            for a in C['SENS'][ds]:
                with threadpool_limits(limits=2): cell=fn(a)
                if cell is None: continue
                ob,dr=null(cell,2000,np.random.default_rng(seed('T4_null',tag,inst,a)))
                advs.append(ob); draws.append(dr); attrs.append(a)
            if not advs: raise RuntimeError(f'No usable {inst} attrs: {tag}')
            pooled=np.concatenate(draws); t5,t1=np.quantile(pooled,[.95,.99])
            result.update({f'{inst}_adv':max(advs),f'{inst}_tau05':t5,f'{inst}_tau01':t1,f'{inst}_exceeds':bool(max(advs)>t5),f'{inst}_attrs':','.join(attrs)})
            # Preserve legacy pooled-attribute null and a selection-aware max null.
            npzout(CK/(tag+'_'+inst+'.npz'),pooled=pooled,max_null=np.max(np.vstack(draws),axis=0),attr_observed=np.array(advs))
        with threadpool_limits(limits=2): tstr,tv=utility(ds,syn,tr,te,r['label_col'])
        result.update(tstr_balacc=tstr,marginal_tv_err=tv)
        jsonout(result,ck); rows.append(result); print(tag,result['mem_adv'],result['attr_adv'],tstr,flush=True)
    df=pd.DataFrame(rows); csvout(df,DEST/'T4_per_release.csv')
    groups=[]
    for (mode,f,ds,eps),g in df.groupby(['mode','fraction','dataset','epsilon'],dropna=False):
        row={'mode':mode,'fraction':f,'dataset':ds,'epsilon':eps,'n_seeds':len(g),'TSTR':g.tstr_balacc.mean(),'TV':g.marginal_tv_err.mean()}
        for a in ['A1_domain_private','A2_budget_misaccounted','A3_no_meaningful_dp']: row[a]=bool(g[a].any())
        for inst in ['mem','attr']:
            pooled=[]; maxnull=[]
            for r in g.itertuples():
                tag=f'{mode}_f{f:.2f}_{ds}_eps{r.epsilon}_seed{r.seed}'; a=np.load(CK/(tag+'_'+inst+'.npz')); pooled.append(a['pooled']); maxnull.append(a['max_null'])
            # broken_eval.py pooled attrs/seeds for its fixed-reference spike floor.
            # Main requested comparator: mean seed statistic versus this pooled tau.
            tau=float(np.quantile(np.concatenate(pooled),.95)); adv=float(g[f'{inst}_adv'].mean())
            row.update({f'{inst}_adv':adv,f'{inst}_tau05':tau,f'{inst}_flag':adv>tau,f'{inst}_selection_aware_mean_tau05':float(np.quantile(np.mean(maxnull,axis=0),.95))})
        row['any_instrument']=row['mem_flag'] or row['attr_flag']; groups.append(row)
    groups=pd.DataFrame(groups); csvout(groups,DEST/'T4_groups.csv')
    counts=[]
    df['cohort']=np.where(df['mode']=='control','control','unsafe')
    for cohort,g in df.groupby('cohort'):
        for inst in ['mem','attr']:
            n=int(g[f'{inst}_exceeds'].sum()); counts.append({'cohort':cohort,'instrument':inst,'n':len(g),'exceed05':n,'expected005':.05*len(g),'binomial_p_illustrative':binomtest(n,len(g),.05,alternative='greater').pvalue})
    csvout(pd.DataFrame(counts),DEST/'T4_exceedance_counts.csv')
    jsonout({'master_seed':MASTER,'B_per_attribute_per_release':2000,'seed_formula':'SHA256 deterministic; derived_seed in each release and evaluation checkpoint','group_method':'Mean over 3 seed max-attribute advantages vs 95th percentile of concatenated per-attribute per-seed nulls, reproducing broken_eval spike pooling; this is a descriptive conservative pooled-cell comparator, not a jointly calibrated max-over-attributes group p-value','null_caveat':'Per-release max over attributes is compared with pooled single-attribute null, as in broken_eval; nominal per-test 5% is not guaranteed after maximizing','TV_caveat':'Original broken_eval utility retained: train-decile histogram excludes synthetic observations outside the real range; TV can therefore understate out-of-range error'},DEST/'T4_methods.json')

if __name__=='__main__': main()
