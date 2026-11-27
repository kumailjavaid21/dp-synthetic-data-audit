# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/support/t3_config_pvalues.py --project-root D:\myproject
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
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from phase5_common import ROOT,OUT,MASTER,seed,csvout,jsonout,npzout,adjust
from phase5_defs import load_defs,COPIES

DEST=OUT/'T3_multiplicity'; CK=DEST/'checkpoints'; B=5000

def preds_function():
    import analysis_10e as AE
    path=COPIES/'memperm.py'; tree=ast.parse(path.read_text(encoding='utf-8'))
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['_band','mem_cell_preds']]
    env={'np':np,'pd':pd,'AE':AE,'REPO':ROOT,'AGE_EDGES':[25,35,45,55,65],'AGE_ATTR':{('acs_pums','AGEP'),('uci_bank_marketing','age'),('uci_heart_disease','age')}}
    exec(compile(tree,str(path),'exec'),env); return env['mem_cell_preds']

def get_mem_cache(r,fn):
    name=f'mem_{r.dataset}__{r.generator}__eps{r.epsilon}__seed{r.seed}__{r.sensitive_attr}.npz'; p=CK/name
    if not p.exists():
        with threadpool_limits(limits=2): c=fn(r.dataset,r.generator,float(r.epsilon),int(r.seed),r.sensitive_attr)
        if c is None: raise RuntimeError(f'Cannot reconstruct {name}')
        ym,pm,yn,pn=c; S=np.r_[ym,yn]; correct=np.r_[pm,pn]==S; member=np.arange(len(S))<len(ym)
        from sklearn.metrics import balanced_accuracy_score
        obs=balanced_accuracy_score(ym,pm)-balanced_accuracy_score(yn,pn)
        npzout(p,S=S,correct=correct,member=member,observed=obs)
    return p

def family(family,C):
    if family=='memorization':
        df=pd.read_csv(ROOT/'outputs_v3/phase2/A_full_measured_panel.csv'); df=df[~df.is_degenerate.astype(bool)].copy(); df['published']=df.aia_advantage
        ref=pd.read_csv(ROOT/'outputs_v3/phase4/memperm_mem_configs.csv').rename(columns={'attr':'sensitive_attr','adv_obs':'reference_mean'})
        fn=preds_function()
    else:
        df=pd.read_csv(OUT/'T2_attr_panel/T2_attr_panel_reproduced.csv'); df=df[df.quarantine_status=='evaluated'].copy(); df['published']=df.published_advantage
        ref=pd.read_csv(ROOT/'outputs_v3/phase2c/C_config_corner.csv').rename(columns={'mean_adv':'reference_mean'})
    cfgkeys=['dataset','generator','sensitive_attr']; check=[]; cache={}; failed=False
    for key,g in df.groupby(cfgkeys,sort=True):
        observed=[]
        for r in g.itertuples():
            if family=='memorization': p=get_mem_cache(r,fn)
            else: p=OUT/'T2_attr_panel/checkpoints'/f'{r.dataset}__{r.generator}__eps{r.epsilon}__seed{r.seed}__{r.sensitive_attr}.npz'
            cache[(r.dataset,r.generator,r.epsilon,r.seed,r.sensitive_attr)]=p
            a=np.load(p); observed.append(float(a['observed']))
        observed=float(np.mean(observed)); rr=ref[(ref.dataset==key[0])&(ref.generator==key[1])&(ref.sensitive_attr==key[2])]
        reference=float(rr.reference_mean.iloc[0]); diff=abs(observed-reference)
        check.append(dict(zip(cfgkeys,key),recomputed_mean=observed,reference_mean=reference,abs_difference=diff,n_cells=len(g)))
        print('sanity',family,*key,'error',diff,flush=True)
        if diff>1e-6:
            failed=True; break
    csvout(pd.DataFrame(check),DEST/f'T3_sanity_{family}.csv')
    if failed:
        jsonout({'status':'NOT COMPUTED','family':family,'reason':'Observed configuration mean differs from required published reference by >1e-6; stopped before permutation as requested','failed_configuration':check[-1],'master_seed':MASTER},DEST/f'T3_status_{family}.json'); return None
    rows=[]
    for (ds,spec),sg in df.groupby(['dataset','sensitive_attr']):
        configs=list(sg.generator.unique()); null=np.zeros((B,len(configs))); ncell={gen:len(sg[sg.generator==gen]) for gen in configs}; obs={gen:0. for gen in configs}
        # Aggregate all epsilon cells into per-record weights before joint permutation.
        # Each draw shares membership masks across every generator and epsilon cell.
        for s,gseed in sg.groupby('seed'):
            tr,te=C['splits'](ds,int(s)); canonical=np.r_[C['label_str'](tr,spec),C['label_str'](te,spec)]
            if (ds,spec) in {('acs_pums','AGEP'),('uci_bank_marketing','age'),('uci_heart_disease','age')}:
                canonical=np.r_[np.digitize(tr[spec],[25,35,45,55,65]),np.digitize(te[spec],[25,35,45,55,65])].astype(str)
            W=np.zeros((len(canonical),len(configs))); constant=np.zeros(len(configs)); member=np.arange(len(canonical))<len(tr)
            for r in gseed.itertuples():
                a=np.load(cache[(r.dataset,r.generator,r.epsilon,r.seed,r.sensitive_attr)]); correct=a['correct'].astype(float); S=a['S']; mem=a['member']; j=configs.index(r.generator)
                if len(S)!=len(canonical) or not np.array_equal(mem,member): raise RuntimeError('Split/record-order alignment mismatch')
                obs[r.generator]+=float(a['observed'])/ncell[r.generator]
                km=len(np.unique(S[mem])); kn=len(np.unique(S[~mem]))
                for cl in np.unique(S):
                    ix=S==cl; nm=int(mem[ix].sum()); nn=int((~mem[ix]).sum())
                    am=1/nm/km if nm else 0.; an=1/nn/kn if nn else 0.
                    W[ix,j]+=correct[ix]*(am+an)/ncell[r.generator]; constant[j]+=correct[ix].sum()*an/ncell[r.generator]
            rng=np.random.default_rng(seed('T3_joint',ds,spec,int(s)))
            for b0 in range(0,B,250):
                nb=min(250,B-b0); mask=np.zeros((nb,len(canonical)))
                for cl in np.unique(canonical):
                    ix=np.flatnonzero(canonical==cl); nm=int(member[ix].sum())
                    if nm==0: continue
                    if nm==len(ix): mask[:,ix]=1.; continue
                    random=rng.random((nb,len(ix))); order=np.argpartition(random,nm-1,axis=1)[:,:nm]
                    mask[np.arange(nb)[:,None],ix[order]]=1.
                with threadpool_limits(limits=2): null[b0:b0+nb]+=mask@W-constant
        for j,gen in enumerate(configs):
            observed=obs[gen]; dr=null[:,j]; tau=float(np.quantile(dr,.95)); pval=(1+int(np.sum(dr>=observed)))/(B+1)
            row={'dataset':ds,'generator':gen,'sensitive_attr':spec,'n_cells':ncell[gen],'T_obs':observed,'tau_config':tau,'T_over_tau':observed/tau if tau else np.nan,'p_raw':pval,'B':B,'master_seed':MASTER,'joint_seed_rule':'SHA256(20261124|T3_joint|dataset|attribute|primary_seed), first 4 bytes uint32 little endian'}
            rows.append(row); npzout(CK/f'null_{family}_{ds}_{gen}_{spec}.npz',draws=dr); jsonout(row,CK/f'config_{family}_{ds}_{gen}_{spec}.json')
        print('permuted',family,ds,spec,flush=True)
    result=pd.DataFrame(rows); h,y=adjust(result.p_raw); result['p_holm_family']=h; result['p_BY_family']=y
    return result

def main():
    CK.mkdir(exist_ok=True); C=load_defs('phase2c_C.py','# ---- main grid pass + null ----')
    # Attribute family can finish independently if memorization fails its gate.
    attr=family('attribute',C); mem=family('memorization',C)
    families=[(name,df) for name,df in [('memorization',mem),('attribute',attr)] if df is not None]
    combined=pd.concat([df.assign(family=name) for name,df in families],ignore_index=True)
    if len(families)==2:
        h,y=adjust(combined.p_raw); combined['p_holm_combined']=h; combined['p_BY_combined']=y
    else:
        combined['p_holm_combined']=np.nan; combined['p_BY_combined']=np.nan
    summaries=[]
    for name,df in families:
        full=combined[combined.family==name].copy(); full['panel']='published_and_T2_exact' if name=='attribute' else 'published_memperm'
        csvout(full,DEST/f'T3_config_pvalues_{name}.csv')
        lowest=full.loc[full.p_raw.idxmin()]; n05=int((full.p_raw<=.05).sum()); n01=int((full.p_raw<=.01).sum())
        summaries.append({'family':name,'n_configs':len(full),'raw_005':n05,'raw_001':n01,'Holm_005':int((full.p_holm_family<=.05).sum()),'BY_005':int((full.p_BY_family<=.05).sum()),'combined_Holm_005':int((full.p_holm_combined<=.05).sum()) if len(families)==2 else 'NOT COMPUTED','combined_BY_005':int((full.p_BY_combined<=.05).sum()) if len(families)==2 else 'NOT COMPUTED','expected005':len(full)*.05,'binomial_p_illustrative':binomtest(n05,len(full),.05,alternative='greater').pvalue,'smallest_p':lowest.p_raw,'smallest_config':f'{lowest.dataset}/{lowest.generator}/{lowest.sensitive_attr}'})
    csvout(pd.DataFrame(summaries),DEST/'T3_summary.csv'); jsonout({'master_seed':MASTER,'B':B,'sanity_tolerance':1e-6,'families_completed':[n for n,_ in families],'attribute_panels':'Full published and T2 reproduced panel coincide to floating precision, so a single result represents both','dependence':'Same within-target-stratum membership permutation shared across epsilon and generators for each dataset/seed; seeds independent. Across sensitive targets strata differ as required.','binomial_note':'Illustrative only: dependent configurations and max-attribute tests do not satisfy independent identically distributed Bernoulli assumptions'},DEST/'T3_methods.json')

if __name__=='__main__': main()
