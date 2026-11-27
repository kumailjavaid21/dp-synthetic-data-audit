# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_instruments.py --project-root D:\myproject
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
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from phase7_common import stat,seed
from phase5_defs import load_defs
from t2_attr_panel import sparse_predict
import analysis_10e as AE
C=load_defs('phase2c_C.py','# ---- main grid pass + null ----')

def score(syn,tr,te,spec,instrument,s):
    sm=np.asarray(C['label_str'](tr,spec),dtype=str); sn=np.asarray(C['label_str'](te,spec),dtype=str); ss=np.asarray(C['label_str'](syn,spec),dtype=str)
    truth=np.r_[sm,sn]; member=np.arange(len(tr)+len(te))<len(tr)
    if instrument=='attribute':
        lv={v:i for i,v in enumerate(pd.unique(np.r_[ss,sm,sn]))}; rev=np.array(list(lv),dtype=str)
        ys=C['_code'](ss,lv)
        if len(np.unique(ys))<2: return {'status':'degenerate_synth_label'}
        qi=C['q_for']('uci_dropout',spec); ps=C['profiles'](syn,qi); pm=C['profiles'](tr,qi); pn=C['profiles'](te,qi)
        pv={v:i for i,v in enumerate(pd.unique(np.r_[ps,pm,pn]))}; tab=sparse_predict(C['_code'](ps,pv),ys,len(pv),len(lv))
        pred=rev[np.r_[tab[C['_code'](pm,pv)],tab[C['_code'](pn,pv)]]]; S=truth.copy(); P=pred.copy()
    else:
        ym,drop=AE._resolve_attr(tr,spec); yn,_=AE._resolve_attr(te,spec); ys,_=AE._resolve_attr(syn,spec)
        if len(np.unique(ys))<2: return {'status':'degenerate_synth_label'}
        feat=[c for c in tr if c not in drop and c in te and c in syn and str(c).lower() not in {'target','target_bin','label','y'}]
        Xm=tr[feat].to_numpy(np.float32); Xn=te[feat].to_numpy(np.float32); Xs=syn[feat].to_numpy(np.float32); rng=np.random.default_rng(s)
        if len(Xs)>5000:
            ix=rng.choice(len(Xs),5000,replace=False); Xs=Xs[ix]; ys=ys[ix]
        with threadpool_limits(limits=2): pm=AE._brute_1nn_predict(Xs,ys,Xm); pn=AE._brute_1nn_predict(Xs,ys,Xn)
        S=np.r_[ym,yn].astype(str); P=np.r_[pm,pn].astype(str); rev=np.array(sorted(set(ss)),dtype=str); pred=rev[np.r_[pm,pn]]
    npc=len(np.unique(P)); obs=stat(S,P,member); status='evaluated' if npc>1 else 'constant_predictor'
    if instrument=='memorization' and not (S==P).any(): status='constant_predictor'
    return {'status':status,'S':S.astype(str),'P':P.astype(str),'member':member,'true_sensitive':truth.astype(str),'semantic_prediction':pred.astype(str),'observed':obs,'n_pred_classes':npc,'n_synth_classes':len(np.unique(ss)),'n_synth_outside_real_schema':int((~np.isin(ss,np.unique(truth))).sum()),'n_false_coded_matches':int(((S==P)&(truth!=pred)).sum()),'semantic_observed':stat(truth,pred,member)}

def variant(a,name):
    m=a['member']; S=a['S'].astype(str).copy(); P=a['P'].astype(str).copy(); eligible=None
    if name.startswith('semantic'):
        S=a['true_sensitive'].astype(str).copy(); P=a['semantic_prediction'].astype(str).copy()
    if name.endswith('merge_lt5'):
        counts=dict(zip(*np.unique(S[m],return_counts=True))); labels=np.unique(np.r_[S,P]); rare=[c for c in labels if counts.get(c,0)<5]
        # Allocate sufficient string width before assigning the other sentinel.
        S=np.where(np.isin(S,rare),'__OTHER__',S); P=np.where(np.isin(P,rare),'__OTHER__',P)
    if name.endswith('common_ge5'):
        cm=dict(zip(*np.unique(S[m],return_counts=True))); cn=dict(zip(*np.unique(S[~m],return_counts=True))); eligible=[c for c in cm if cm[c]>=5 and cn.get(c,0)>=5]
    return S,P,eligible

def joint_test(items,B=20000,variant_name='primary',stream='B'):
    # Items share one configuration, and store each release's unchanged per-record
    # predictions. The actual raw sensitive values define permutation strata.
    observed=[]; null=np.zeros(B); cell_nulls={}; seedrows=[]
    for s in sorted({int(r['seed']) for r in items}):
        g=[r for r in items if int(r['seed'])==s]; arrays=[]
        for r in g:
            with np.load(r['cache_path'],allow_pickle=False) as z: a={k:z[k] for k in z.files}
            arrays.append(a)
        canonical=arrays[0]['true_sensitive']; member=arrays[0]['member']; subset=[variant(a,variant_name) for a in arrays]
        S=subset[0][0]; eligible=subset[0][2]
        if any(not np.array_equal(a['member'],member) or not np.array_equal(a['true_sensitive'],canonical) for a in arrays): raise RuntimeError('Shared-record alignment mismatch')
        if any(not np.array_equal(v[0],S) or v[2]!=eligible for v in subset): raise RuntimeError('Variant labels differ across epsilon cells')
        correct=np.column_stack([v[0]==v[1] for v in subset]).astype(float); obs=np.array([stat(v[0],v[1],member,eligible) for v in subset])
        if not np.isfinite(obs).all(): raise RuntimeError(f'Variant has no eligible classes: {variant_name}')
        observed.extend(obs.tolist()); draw=np.empty((B,len(g))); rngseed=seed('joint',stream,g[0]['target'],s); rng=np.random.default_rng(rngseed)
        classes=np.unique(S) if eligible is None else np.array(eligible); strata=[np.flatnonzero(canonical==c) for c in np.unique(canonical)]
        with threadpool_limits(limits=2):
            for b0 in range(0,B,250):
                nb=min(250,B-b0); mask=np.zeros((nb,len(S)))
                for ix in strata:
                    nm=int(member[ix].sum())
                    if not nm: continue
                    if nm==len(ix): mask[:,ix]=1.; continue
                    order=np.argpartition(rng.random((nb,len(ix))),nm-1,axis=1)[:,:nm]; mask[np.arange(nb)[:,None],ix[order]]=1.
                am=np.zeros((nb,len(g))); an=np.zeros_like(am); km=np.zeros(nb); kn=np.zeros(nb)
                for cl in classes:
                    ix=np.flatnonzero(S==cl); mm=mask[:,ix]; nm=mm.sum(1); nn=len(ix)-nm; hit=mm@correct[ix]; total=correct[ix].sum(0); vm=nm>0; vn=nn>0
                    am[vm]+=hit[vm]/nm[vm,None]; an[vn]+=(total-hit[vn])/nn[vn,None]; km+=vm; kn+=vn
                draw[b0:b0+nb]=am/km[:,None]-an/kn[:,None]
        null+=draw.sum(1)/len(items)
        for j,r in enumerate(g): cell_nulls[r['cell_id']]={'observed':float(obs[j]),'p_hat':float((1+np.sum((draw[:,j]>obs[j])|np.isclose(draw[:,j],obs[j],atol=1e-12,rtol=0)))/(B+1))}
        seedrows.append({'stream':stream,'target':g[0]['target'],'primary_or_new_seed':s,'derived_permutation_seed':rngseed,'master_seed':20261127,'B':B,'variant':variant_name})
    T=float(np.mean(observed)); p=float((1+np.sum((null>T)|np.isclose(null,T,atol=1e-12,rtol=0)))/(B+1))
    return {'T_obs':T,'p_hat':p,'MC_SE':float(np.sqrt(p*(1-p)/B)),'B':B,'n_cells':len(items),'variant':variant_name},null,cell_nulls,seedrows

def bootstrap(items,stream,B=10000):
    groups={s:[float(r['observed']) for r in items if int(r['seed'])==s] for s in sorted({int(r['seed']) for r in items})}; keys=list(groups); sums=np.array([sum(groups[s]) for s in keys]); counts=np.array([len(groups[s]) for s in keys]); ss=seed('bootstrap',stream); ix=np.random.default_rng(ss).integers(len(keys),size=(B,len(keys))); draws=sums[ix].sum(1)/counts[ix].sum(1)
    return {'mean':float(sums.sum()/counts.sum()),'ci95_low':float(np.quantile(draws,.025)),'ci95_high':float(np.quantile(draws,.975)),'bootstrap_seed':ss,'bootstrap_B':B,'n_seed_clusters':len(keys)},draws
