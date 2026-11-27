# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/support/t2_attr_panel.py --project-root D:\myproject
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
import time
import numpy as np
import pandas as pd
from phase5_common import ROOT,OUT,MASTER,seed,csvout,jsonout,mdout,npzout
from phase5_defs import load_defs

DEST=OUT/'T2_attr_panel'
CK=DEST/'checkpoints'
KEY=['dataset','generator','epsilon','seed','sensitive_attr']

def sparse_predict(ps,ys,P,K):
    # Same profile-wise argmax, global fallback and first-label tie break as
    # phase2c_C.predict_table; avoid a potentially huge dense P-by-K table.
    pair,cnt=np.unique(ps.astype(np.int64)*K+ys,return_counts=True)
    profile=pair//K; label=pair%K
    order=np.lexsort((label,-cnt,profile))
    a=profile[order]; first=np.r_[True,a[1:]!=a[:-1]]
    tab=np.full(P,int(np.bincount(ys,minlength=K).argmax()),dtype=np.int64)
    ix=order[first]; tab[profile[ix]]=label[ix]
    return tab

def main():
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----')
    CK.mkdir(exist_ok=True)
    pub=pd.read_csv(ROOT/'outputs_v3/phase2c/C_grid_cells.csv')
    p4=load_defs('phase4.py','if "--smoke" in sys.argv')
    rows=[]; t0=time.time()
    for key,group in pub.groupby(['dataset','generator','epsilon','seed'],sort=False):
        ds,gen,eps,s=key; tag=f'{ds}__{gen}__eps{eps}__seed{s}'
        ck=CK/(tag+'.json')
        if ck.exists(): rows.extend(json.loads(ck.read_text())); continue
        sp=ROOT/'outputs_v2/grid'/ds/gen/f'eps{eps}'/f'seed{s}'/'synth.csv'
        batch=[]
        if sp.exists():
            syn=pd.read_csv(sp); tr,te=C['splits'](ds,int(s))
        for r in group.itertuples():
            spec=r.sensitive_attr
            row={k:getattr(r,k) for k in KEY}
            row.update(published_status=r.status,published_advantage=r.qi_advantage,published_is_degenerate=r.is_degenerate,derived_seed=seed('T2',*key,spec))
            if not sp.exists(): row['quarantine_status']='skipped_release'; batch.append(row); continue
            ss=C['label_str'](syn,spec); sm=C['label_str'](tr,spec); sn=C['label_str'](te,spec)
            ps=C['profiles'](syn,C['q_for'](ds,spec)); pm=C['profiles'](tr,C['q_for'](ds,spec)); pn=C['profiles'](te,C['q_for'](ds,spec))
            if any(x is None for x in [ss,sm,sn,ps,pm,pn]): raise RuntimeError(f'Missing labels/profiles {row}')
            lv={v:i for i,v in enumerate(pd.unique(np.concatenate([ss,sm,sn])))}
            pv={v:i for i,v in enumerate(pd.unique(np.concatenate([ps,pm,pn])))}
            ys=C['_code'](ss,lv); ym=C['_code'](sm,lv); yn=C['_code'](sn,lv)
            row['n_synth_classes']=len(np.unique(ys))
            if len(np.unique(ys))<2: row['quarantine_status']='degenerate_synth_label'; batch.append(row); continue
            tab=sparse_predict(C['_code'](ps,pv),ys,len(pv),len(lv))
            predm=tab[C['_code'](pm,pv)]; predn=tab[C['_code'](pn,pv)]
            bm=C['fast_balacc'](ym,predm); bn=C['fast_balacc'](yn,predn)
            row.update(recomputed_advantage=float(bm-bn),abs_difference=float(abs(bm-bn-r.qi_advantage)),n_pred_classes=int(len(np.unique(np.r_[predm,predn]))))
            row['quarantine_status']='constant_predictor' if row['n_pred_classes']<=1 else 'evaluated'
            # Diagnose the phase4 public-label filter without changing primary predictions.
            real_schema=pd.unique(np.r_[sm,sn]); keep=np.isin(ss,real_schema)
            row['phase4_kept_rows']=int(keep.sum()); row['phase4_kept_classes']=len(np.unique(ss[keep]))
            row['phase4_loadable']=bool(keep.sum()>=2 and row['phase4_kept_classes']>=2)
            if row['quarantine_status']=='evaluated':
                S=np.r_[ym,yn]; correct=np.r_[predm,predn]==S; member=np.arange(len(S))<len(ym)
                npzout(CK/(tag+'__'+spec.replace('/','_')+'.npz'),S=S,correct=correct,member=member,observed=bm-bn)
            batch.append(row)
        jsonout(batch,ck); rows.extend(batch)
        if len(rows)%100<4: print('T2',len(rows),'elapsed',time.time()-t0,flush=True)
    df=pd.DataFrame(rows); csvout(df,DEST/'T2_attr_panel_reproduced.csv')
    ev=df[df.quarantine_status=='evaluated']
    metrics=[]
    for col in ['generator','dataset']:
        for key,g in ev.groupby(col): metrics.append({'axis':col,'value':key,'n':len(g),'exact_1e6':int((g.abs_difference<=1e-6).sum()),'max_abs_error':g.abs_difference.max(),'median_abs_error':g.abs_difference.median()})
    csvout(pd.DataFrame(metrics),DEST/'T2_errors_by_group.csv')
    csvout(ev[~ev.phase4_loadable.astype(bool)],DEST/'T2_phase4_unloadable_cells.csv')
    from scipy.stats import hypergeom
    pooled=[]; perds={}; null_records=[]
    for r in ev.itertuples():
        tag=f'{r.dataset}__{r.generator}__eps{r.epsilon}__seed{r.seed}__{r.sensitive_attr}'
        a=np.load(CK/(tag+'.npz')); S=a['S']; corr=a['correct']; member=a['member']
        rng=np.random.default_rng(seed('T2_null',r.dataset,r.generator,r.epsilon,r.seed,r.sensitive_attr))
        # Independent cell null: exact hypergeometric reduction, including classes
        # absent on one evaluation side (each side averages its present classes).
        dr=np.zeros(2000); cm=np.unique(S[member]); cn=np.unique(S[~member])
        for cl in np.unique(S):
            ix=S==cl; n=int(ix.sum()); k=int(corr[ix].sum()); nm=int(member[ix].sum()); nn=n-nm
            h=rng.hypergeometric(k,n-k,nm,size=2000)
            if nm: dr+=h/nm/len(cm)
            if nn: dr-=(k-h)/nn/len(cn)
        pooled.append(dr); perds.setdefault(r.dataset,[]).append(dr)
    globalnull=np.concatenate(pooled); tau5,tau1=np.quantile(globalnull,[.95,.99])
    drows=[]
    for ds,v in perds.items():
        a=np.concatenate(v); t5,t1=np.quantile(a,[.95,.99]); fit=a.reshape(-1,2000)[:,::2].ravel(); hold=a.reshape(-1,2000)[:,1::2].ravel()
        drows.append({'dataset':ds,'n_cells':len(v),'tau05':t5,'tau01':t1,'fpr05':float(np.mean(a>t5)),'fpr01':float(np.mean(a>t1)),'heldout_fpr05':float(np.mean(hold>np.quantile(fit,.95))),'heldout_fpr01':float(np.mean(hold>np.quantile(fit,.99)))})
    dft=pd.DataFrame(drows); csvout(dft,DEST/'T2_perdataset_tau.csv')
    cfg=ev.groupby(['dataset','generator','sensitive_attr']).agg(n_cells=('recomputed_advantage','size'),mean_adv=('recomputed_advantage','mean')).reset_index()
    cfg['global05']=cfg.mean_adv>tau5; cfg['global01']=cfg.mean_adv>tau1
    cfg['dataset05']=cfg.mean_adv>cfg.dataset.map(dft.set_index('dataset').tau05)
    cfg['dataset01']=cfg.mean_adv>cfg.dataset.map(dft.set_index('dataset').tau01)
    csvout(cfg,DEST/'T2_config_exceedance.csv')
    info={'master_seed':MASTER,'subseed_rule':'uint32 little-endian first 4 SHA256 bytes of 20261124|task|dataset|generator|epsilon|seed|target','split_seeds':'preserved primary seeds 11,22,33,44,55','planned':len(df),'buckets':df.quarantine_status.value_counts().to_dict(),'evaluated':len(ev),'n_configs':len(cfg),'exact_1e6':int((ev.abs_difference<=1e-6).sum()),'max_abs_error':ev.abs_difference.max(),'median_abs_error':ev.abs_difference.median(),'phase4_unloadable':int((~ev.phase4_loadable.astype(bool)).sum()),'B':2000,'tau05':tau5,'tau01':tau1,'fpr05':float(np.mean(globalnull>tau5)),'fpr01':float(np.mean(globalnull>tau1)),'global05':int(cfg.global05.sum()),'global01':int(cfg.global01.sum()),'dataset05':int(cfg.dataset05.sum()),'dataset01':int(cfg.dataset01.sum())}
    jsonout(info,DEST/'T2_summary.json'); print(info,flush=True)

if __name__=='__main__': main()
