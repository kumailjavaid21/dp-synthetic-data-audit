# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/support/t4_evaluate_v2.py --project-root D:\myproject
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
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
from phase5_common import ROOT,OUT,MASTER,csvout,jsonout,npzout
from phase5_defs import load_defs
from t4_evaluate import mem,attr,DEST,CK

def main():
    import analysis_10e as AE
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); old=pd.read_csv(DEST/'T4_per_release.csv'); release=pd.read_csv(DEST/'T4_release_inventory.csv')
    newck=DEST/'quarantine_checkpoints'; newck.mkdir(exist_ok=True); rows=[]; details=[]
    for r in old.to_dict('records'):
        ds=r['dataset']; s=int(r['seed']); mode=r['mode']; f=r['fraction']; eps=r['epsilon']; tag=f'{mode}_f{f:.2f}_{ds}_eps{eps}_seed{s}'
        ck=newck/(tag+'.json')
        if ck.exists():
            data=json.loads(ck.read_text()); rows.append(data['result']); details.extend(data['cells']); continue
        if mode=='control': path=ROOT/'outputs_v2/grid'/ds/'mst'/f'eps{eps}'/f'seed{s}'/'synth.csv'
        else: path=release[(release['mode']==mode)&(release.fraction==f)&(release.dataset==ds)&(release.seed==s)].synth_path.iloc[0]
        syn=pd.read_csv(path); tr,te=C['splits'](ds,s); cells=[]
        for inst in ['mem','attr']:
            cached=np.load(CK/(tag+'_'+inst+'.npz')); oldattrs=r[f'{inst}_attrs'].split(','); olddraws=cached['pooled'].reshape(len(oldattrs),2000); oldobs=cached['attr_observed']; kept=[]
            for a in C['SENS'][ds]:
                with threadpool_limits(limits=2): c=mem(AE,ds,a,syn,tr,te,s) if inst=='mem' else attr(C,ds,a,syn,tr,te)
                detail={'mode':mode,'fraction':f,'dataset':ds,'seed':s,'epsilon':eps,'instrument':inst,'target':a}
                if c is None:
                    detail['quarantine_status']='degenerate_synth_label'; cells.append(detail); continue
                ym,pm,yn,pn=c; npc=len(np.unique(np.r_[pm,pn])); bm=balanced_accuracy_score(ym,pm); bn=balanced_accuracy_score(yn,pn)
                deg=npc<=1 or (inst=='mem' and bm==0 and bn==0)
                detail.update(n_pred_classes=npc,adv=bm-bn,quarantine_status='constant_predictor' if deg else 'evaluated'); cells.append(detail)
                if not deg: kept.append(a)
            valid=[oldattrs.index(a) for a in kept]; r[f'{inst}_n_evaluated_targets']=len(valid); r[f'{inst}_evaluated_targets']=','.join(kept); r[f'{inst}_status']='evaluated' if valid else 'quarantined_no_evaluable_target'
            if valid:
                pooled=olddraws[valid].ravel(); adv=float(max(oldobs[valid])); t5,t1=np.quantile(pooled,[.95,.99]); r.update({f'{inst}_adv':adv,f'{inst}_tau05':float(t5),f'{inst}_tau01':float(t1),f'{inst}_exceeds':bool(adv>t5)})
            else:
                pooled=np.array([]); r.update({f'{inst}_adv':float('nan'),f'{inst}_tau05':float('nan'),f'{inst}_tau01':float('nan'),f'{inst}_exceeds':False})
            npzout(newck/(tag+'_'+inst+'.npz'),pooled=pooled)
        jsonout({'result':r,'cells':cells},ck); rows.append(r); details.extend(cells); print('quarantine checked',tag,flush=True)
    df=pd.DataFrame(rows); csvout(df,DEST/'T4_per_release.csv'); csvout(pd.DataFrame(details),DEST/'T4_target_quarantine.csv')
    groups=[]
    for (mode,f,ds,eps),g in df.groupby(['mode','fraction','dataset','epsilon'],dropna=False):
        row={'mode':mode,'fraction':f,'dataset':ds,'epsilon':eps,'n_seeds':len(g),'TSTR':g.tstr_balacc.mean(),'TV':g.marginal_tv_err.mean()}
        for a in ['A1_domain_private','A2_budget_misaccounted','A3_no_meaningful_dp']: row[a]=bool(g[a].any())
        for inst in ['mem','attr']:
            pooled=[]
            for r in g.itertuples():
                tag=f'{mode}_f{f:.2f}_{ds}_eps{r.epsilon}_seed{r.seed}'; p=np.load(newck/(tag+'_'+inst+'.npz'))['pooled']
                if len(p): pooled.append(p)
            n=int(g[f'{inst}_status'].eq('evaluated').sum()); adv=float(g[f'{inst}_adv'].mean()); tau=float(np.quantile(np.concatenate(pooled),.95)) if pooled else float('nan')
            row.update({f'{inst}_n_evaluated_seeds':n,f'{inst}_adv':adv,f'{inst}_tau05':tau,f'{inst}_flag':bool(n==3 and adv>tau),f'{inst}_status':'evaluated' if n==3 else 'NOT COMPUTED: not all seed instruments evaluable'})
        row['any_instrument']=row['mem_flag'] or row['attr_flag']; groups.append(row)
    csvout(pd.DataFrame(groups),DEST/'T4_groups.csv'); counts=[]; df['cohort']=np.where(df['mode']=='control','control','unsafe')
    for cohort,g in df.groupby('cohort'):
        for inst in ['mem','attr']:
            eligible=g[g[f'{inst}_status']=='evaluated']; count=int(eligible[f'{inst}_exceeds'].sum()); n=len(eligible)
            counts.append({'cohort':cohort,'instrument':inst,'n':len(g),'n_evaluated':n,'n_quarantined':len(g)-n,'exceed05':count,'expected005_evaluated':.05*n,'binomial_p_illustrative':binomtest(count,n,.05,alternative='greater').pvalue if n else np.nan})
    csvout(pd.DataFrame(counts),DEST/'T4_exceedance_counts.csv')
    jsonout({'authoritative_executable':'t4_evaluate_v2.py after t4_evaluate.py','master_seed':MASTER,'new_randomness':'none; exact cached null draws reused, excluding quarantined target cells','quarantine':'Same main-panel rules: <2 synthetic labels excluded; constant predictors excluded; memorization also excludes zero/zero balanced accuracy. A release with no evaluable target is quarantined, not reported as a tested zero.','group_decision':'Require all 3 seeds evaluable; mean of release maxima versus concatenated eligible target/seed null quantile','utility':'Unchanged classifier and TV values from original paired evaluator','sources':'T4_target_quarantine.csv and numbered T4_per_release/T4_groups/T4_exceedance_counts CSVs are authoritative'},DEST/'T4_final_methods.json')

if __name__=='__main__': main()
