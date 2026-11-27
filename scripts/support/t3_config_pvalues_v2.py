# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/support/t3_config_pvalues_v2.py --project-root D:\myproject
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
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
from phase5_common import ROOT,OUT,MASTER,seed,csvout,jsonout,npzout,adjust
from phase5_defs import load_defs
from t3_config_pvalues import get_mem_cache,preds_function,DEST,CK,B

def permutation(ds,spec,sg,cache,C):
    configs=sorted(sg.generator.unique()); ncell={g:len(sg[sg.generator==g]) for g in configs}
    result=np.zeros((B,len(configs))); observed=np.zeros(len(configs))
    for s,gseed in sg.groupby('seed'):
        tr,te=C['splits'](ds,int(s)); canonical=np.r_[C['label_str'](tr,spec),C['label_str'](te,spec)]
        if (ds,spec) in {('acs_pums','AGEP'),('uci_bank_marketing','age'),('uci_heart_disease','age')}:
            canonical=np.r_[np.digitize(tr[spec],[25,35,45,55,65]),np.digitize(te[spec],[25,35,45,55,65])].astype(str)
        D=np.zeros((len(canonical),len(configs))); Sref=None
        member=np.arange(len(canonical))<len(tr)
        for r in gseed.itertuples():
            a=np.load(cache[(r.dataset,r.generator,r.epsilon,r.seed,r.sensitive_attr)]); S=a['S']; correct=a['correct']; j=configs.index(r.generator)
            if len(S)!=len(canonical) or not np.array_equal(a['member'],member): raise RuntimeError('Split mismatch')
            if Sref is None: Sref=S.copy()
            if not np.array_equal(Sref,S): raise RuntimeError('Encoded real labels differ across releases')
            D[:,j]+=correct/ncell[r.generator]; observed[j]+=float(a['observed'])/ncell[r.generator]
        classes=np.unique(Sref); rng=np.random.default_rng(seed('T3_joint',ds,spec,int(s)))
        # Recompute each class denominator under EVERY permutation. This preserves
        # the exact legacy coded-label statistic even if train/test category codes
        # differ; permutation strata are the underlying real sensitive values.
        for b0 in range(0,B,250):
            nb=min(250,B-b0); mask=np.zeros((nb,len(canonical)))
            for cl in np.unique(canonical):
                ix=np.flatnonzero(canonical==cl); nm=int(member[ix].sum())
                if not nm: continue
                if nm==len(ix): mask[:,ix]=1.; continue
                order=np.argpartition(rng.random((nb,len(ix))),nm-1,axis=1)[:,:nm]
                mask[np.arange(nb)[:,None],ix[order]]=1.
            am=np.zeros((nb,len(configs))); an=np.zeros_like(am); km=np.zeros(nb); kn=np.zeros(nb)
            for cl in classes:
                ix=np.flatnonzero(Sref==cl); mm=mask[:,ix]; nm=mm.sum(1); nn=len(ix)-nm
                with threadpool_limits(limits=2): hit=mm@D[ix]
                total=D[ix].sum(0); vm=nm>0; vn=nn>0
                am[vm]+=hit[vm]/nm[vm,None]; an[vn]+=(total-hit[vn])/nn[vn,None]; km+=vm; kn+=vn
            result[b0:b0+nb]+=am/km[:,None]-an/kn[:,None]
    return configs,ncell,observed,result

def main():
    CK.mkdir(exist_ok=True); C=load_defs('phase2c_C.py','# ---- main grid pass + null ----')
    attrs=[json.loads(p.read_text()) for p in CK.glob('config_attribute_*.json')]
    if len(attrs)!=49: raise RuntimeError('Expected all completed attribute checkpoints')
    attr=pd.DataFrame(attrs); h,y=adjust(attr.p_raw); attr['p_holm_family']=h; attr['p_BY_family']=y
    # Record completed attribute results before the independent memorization gate.
    csvout(attr.assign(panel='published_and_T2_exact'),DEST/'T3_config_pvalues_attribute.csv')
    df=pd.read_csv(ROOT/'outputs_v3/phase2/A_full_measured_panel.csv'); df=df[~df.is_degenerate.astype(bool)].copy()
    ref=pd.read_csv(ROOT/'outputs_v3/phase4/memperm_mem_configs.csv').rename(columns={'attr':'sensitive_attr','adv_obs':'reference_mean'})
    fn=preds_function(); cache={}; checks=[]; failed=False
    for (ds,gen,spec),g in df.groupby(['dataset','generator','sensitive_attr']):
        obs=[]
        for r in g.itertuples():
            p=get_mem_cache(r,fn); cache[(r.dataset,r.generator,r.epsilon,r.seed,r.sensitive_attr)]=p
            a=np.load(p); obs.append(float(a['observed']))
        observed=float(np.mean(obs)); reference=float(ref[(ref.dataset==ds)&(ref.generator==gen)&(ref.sensitive_attr==spec)].reference_mean.iloc[0]); err=abs(observed-reference)
        checks.append({'dataset':ds,'generator':gen,'sensitive_attr':spec,'n_cells':len(g),'recomputed_mean':observed,'reference_mean':reference,'abs_difference':err})
        print('sanity',ds,gen,spec,err,flush=True)
        if err>1e-6: failed=True; break
    csvout(pd.DataFrame(checks),DEST/'T3_sanity_memorization.csv')
    memrows=[]
    if not failed:
        for (ds,spec),sg in df.groupby(['dataset','sensitive_attr']):
            configs,ncell,obs,null=permutation(ds,spec,sg,cache,C)
            for j,gen in enumerate(configs):
                dr=null[:,j]; tau=float(np.quantile(dr,.95)); row={'dataset':ds,'generator':gen,'sensitive_attr':spec,'n_cells':ncell[gen],'T_obs':obs[j],'tau_config':tau,'T_over_tau':obs[j]/tau if tau else np.nan,'p_raw':(1+int((dr>=obs[j]).sum()))/(B+1),'B':B,'master_seed':MASTER}
                p=CK/f'null_memorization_v2_{ds}_{gen}_{spec}.npz'
                if not p.exists(): npzout(p,draws=dr)
                jsonout(row,CK/f'config_memorization_v2_{ds}_{gen}_{spec}.json'); memrows.append(row)
            print('permuted',ds,spec,flush=True)
    else: jsonout({'status':'NOT COMPUTED','reason':'Required observed-mean sanity gate exceeded 1e-6; stopped before permutation','failed_configuration':checks[-1]},DEST/'T3_status_memorization.json')
    families=[('attribute',attr)]
    if memrows:
        mem=pd.DataFrame(memrows); h,y=adjust(mem.p_raw); mem['p_holm_family']=h; mem['p_BY_family']=y; families.insert(0,('memorization',mem))
    combined=pd.concat([g.assign(family=n) for n,g in families],ignore_index=True)
    if len(families)==2: combined['p_holm_combined'],combined['p_BY_combined']=adjust(combined.p_raw)
    else: combined['p_holm_combined']=np.nan; combined['p_BY_combined']=np.nan
    summaries=[]
    for name,_ in families:
        g=combined[combined.family==name].copy(); g['panel']='published_and_T2_exact' if name=='attribute' else 'published_memperm'; csvout(g,DEST/f'T3_config_pvalues_{name}.csv')
        low=g.loc[g.p_raw.idxmin()]; n05=int((g.p_raw<=.05).sum()); n01=int((g.p_raw<=.01).sum())
        summaries.append({'family':name,'n_configs':len(g),'raw_005':n05,'raw_001':n01,'Holm_005':int((g.p_holm_family<=.05).sum()),'BY_005':int((g.p_BY_family<=.05).sum()),'combined_Holm_005':int((g.p_holm_combined<=.05).sum()) if len(families)==2 else 'NOT COMPUTED','combined_BY_005':int((g.p_BY_combined<=.05).sum()) if len(families)==2 else 'NOT COMPUTED','expected005':len(g)*.05,'binomial_p_illustrative':binomtest(n05,len(g),.05,alternative='greater').pvalue,'smallest_p':low.p_raw,'smallest_config':f'{low.dataset}/{low.generator}/{low.sensitive_attr}'})
    csvout(pd.DataFrame(summaries),DEST/'T3_summary.csv')
    jsonout({'master_seed':MASTER,'B':B,'sanity_max_abs_difference':max(r['abs_difference'] for r in checks),'families_completed':[n for n,_ in families],'seed_rule':'first 4 SHA256 bytes, little endian uint32, of 20261124|T3_joint|dataset|sensitive_attr|primary_seed','coding_note':'Legacy raw categories are separately encoded in train and test; Nacionality code groups differ from underlying category groups. Strata use true raw categories and v2 recomputes code-class denominators per draw, retaining exactly the published statistic. This preserves reproducibility but does not endorse the legacy semantic coding.','attribute_panels':'Published and reconstructed T2 panels coincide; shared results apply to both','binomial_note':'Illustrative only under dependence; this is not a joint family test'},DEST/'T3_methods.json')

if __name__=='__main__': main()
