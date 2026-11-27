# Produces: outputs_v3/phase8/; original algorithms retained.
# Run: python scripts/phase8/phase8_s2.py --project-root D:\myproject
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
from phase8_common import *
from phase8_engine import conditional_means
from phase5_defs import load_defs

DEST=OUT/'S2_config'
AGE={('acs_pums','AGEP'),('uci_bank_marketing','age'),('uci_heart_disease','age')}

def get_plan(family):
    if family=='attribute':
        panel=readcsv(ROOT/'outputs_v3/phase5/T2_attr_panel/T2_attr_panel_reproduced.csv'); panel=panel[panel.quarantine_status=='evaluated'].copy(); panel['published_adv']=panel.recomputed_advantage
    else:
        panel=readcsv(ROOT/'outputs_v3/phase2/A_full_measured_panel.csv'); panel=panel[~panel.is_degenerate.astype(bool)].copy(); panel['published_adv']=panel.aia_advantage
    oldpath=latest(ROOT/'outputs_v3/phase5/T3_multiplicity'/f'T3_config_pvalues_{family}.csv'); old=readcsv(oldpath); panel['family']=family; panel['config']=[f'{r.dataset}/{r.generator}/{r.sensitive_attr}' for r in panel.itertuples()]; paths=[]
    for r in panel.itertuples():
        tag=f'{r.dataset}__{r.generator}__eps{float(r.epsilon)}__seed{int(r.seed)}__{r.sensitive_attr}.npz'
        paths.append(str(ROOT/'outputs_v3/phase5/T2_attr_panel/checkpoints'/tag) if family=='attribute' else str(ROOT/'outputs_v3/phase5/T3_multiplicity/checkpoints'/('mem_'+tag)))
    panel['cache_path']=paths; old['config']=[f'{r.dataset}/{r.generator}/{r.sensitive_attr}' for r in old.itertuples()]
    if set(panel.config)!=set(old.config): raise RuntimeError('Old T3 configuration set mismatch')
    if len(panel)!=int(old.n_cells.sum()): raise RuntimeError('Old T3 cell count mismatch')
    return panel,old,oldpath

def worker(family):
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); plan,old,oldpath=get_plan(family); cache=DEST/'checkpoints'; cache.mkdir(exist_ok=True); seeds=[]; failures=[]
    missing=plan[~plan.cache_path.map(lambda p:Path(p).exists())]
    cout(missing,DEST/f'S2_missing_cache_{family}.csv')
    # Missing caches are recorded before any scoring fallback; this run expects
    # the complete T3 caches. No release or generator is touched here.
    for (ds,target,s),g in plan.groupby(['dataset','sensitive_attr','seed'],sort=True):
        s=int(s); tag=f'{family}__{ds}__{target}__seed{s}'; checkpoint=cache/(tag+'.json')
        if checkpoint.exists(): seeds.extend(readj(checkpoint)['rows']); continue
        tr,te=C['splits'](ds,s)
        canonical=np.r_[C['label_str'](tr,target),C['label_str'](te,target)].astype(str)
        if (ds,target) in AGE: canonical=np.r_[np.digitize(tr[target],C['AGE_EDGES']),np.digitize(te[target],C['AGE_EDGES'])].astype(str)
        cells=[]
        for r in g.itertuples():
            if not Path(r.cache_path).exists(): failures.append({'config':r.config,'seed':s,'reason':'Missing per-record cache','cache_path':r.cache_path}); continue
            a=arrays(r.cache_path,['S','correct','member','observed']); cells.append({'config':r.config,'S':a['S'],'correct':a['correct'],'member':a['member'],'observed':float(a['observed'])})
        if not cells: continue
        derived=seed('S2',family,ds,target,s)
        configs,observed,draws,identity,dynamic=conditional_means(cells,canonical,10000,derived,cache/(tag+'.npz'))
        batch=[]
        for j,cfg in enumerate(configs):
            gc=g[g.config==cfg]; p,count=pvalue(draws[:,j],observed[j]); row={'family':family,'dataset':ds,'generator':gc.generator.iloc[0],'sensitive_attr':target,'config':cfg,'seed':s,'n_cells':len(gc),'T_s':float(observed[j]),'p_s':p,'ge_count':count,'B':10000,'master_seed':MASTER,'derived_seed':derived,'identity_T':float(identity[j]),'identity_abs_error':float(abs(identity[j]-observed[j])),'class_denominators_recomputed':dynamic}
            if len([r for r in cells if r['config']==cfg])!=len(gc): row['status']='NOT COMPUTED: incomplete cache set'
            else: row['status']='COMPUTED'
            batch.append(row)
        jout({'rows':batch},checkpoint); seeds.extend(batch); print('S2',family,ds,target,s,'configs',len(configs),'dynamic',dynamic,flush=True)
    cout(pd.DataFrame(seeds),DEST/f'S2_seed_pvalues_{family}.csv'); cout(pd.DataFrame(failures,columns=['config','seed','reason','cache_path']),DEST/f'S2_failures_{family}.csv')

def finalize():
    combined=[]
    for family in ['memorization','attribute']:
        plan,old,oldpath=get_plan(family); seedpath=latest(DEST/f'S2_seed_pvalues_{family}.csv'); ss=readcsv(seedpath); rows=[]
        for r in old.itertuples():
            g=ss[ss.config==r.config].sort_values('seed'); original=plan[plan.config==r.config]; valid=g[g.status=='COMPUTED']; complete=len(g)==original.seed.nunique() and len(valid)==len(g) and int(g.n_cells.sum())==len(original)
            am,bf=combine(valid.p_s) if complete else (np.nan,np.nan); T=float(np.average(valid.T_s,weights=valid.n_cells)) if len(valid) else np.nan
            row={'family':family,'dataset':r.dataset,'generator':r.generator,'sensitive_attr':r.sensitive_attr,'config':r.config,'S':len(valid),'n_cells':len(original),'T_obs':T,'T_obs_mean_seeds':float(valid.T_s.mean()) if len(valid) else np.nan,'old_T3_T_obs':r.T_obs,'observed_abs_error':abs(T-r.T_obs),'p_AM2':am,'p_Bonf':bf,'old_T3_p':r.p_raw,'old_T3_Holm_family':r.p_holm_family,'old_T3_BY_family':r.p_BY_family,'B_per_seed':10000,'master_seed':MASTER,'identity_max_abs_error':float(g.identity_abs_error.max()) if len(g) else np.nan,'status':'COMPUTED' if complete else 'NOT COMPUTED: incomplete cached seed/cell set','old_source':str(oldpath)}
            for x in g.itertuples(): row[f'p_seed{x.seed}']=x.p_s; row[f'T_seed{x.seed}']=x.T_s; row[f'n_cells_seed{x.seed}']=x.n_cells
            if complete and row['observed_abs_error']>=1e-9: raise RuntimeError('Configuration mean no longer matches T3')
            rows.append(row)
        df=pd.DataFrame(rows)
        for method in ['AM2','Bonf']:
            # Unknown p-values are set to 1 only for conservative adjustment of
            # other rows; unavailable tests themselves remain NOT COMPUTED.
            h,y=adjust(df[f'p_{method}'].fillna(1)); df[f'{method}_Holm_family_p']=h; df[f'{method}_BY_family_p']=y
            df[f'{method}_Holm_family_reject']=(h<=.05)&df[f'p_{method}'].notna(); df[f'{method}_BY_family_reject']=(y<=.05)&df[f'p_{method}'].notna()
        combined.append(df)
    allrows=pd.concat(combined,ignore_index=True)
    for method in ['AM2','Bonf']:
        h,y=adjust(allrows[f'p_{method}'].fillna(1)); allrows[f'{method}_Holm_combined_p']=h; allrows[f'{method}_BY_combined_p']=y; allrows[f'{method}_Holm_combined_reject']=(h<=.05)&allrows[f'p_{method}'].notna(); allrows[f'{method}_BY_combined_reject']=(y<=.05)&allrows[f'p_{method}'].notna()
    summary=[]
    for family,g in allrows.groupby('family',sort=False):
        cout(g,DEST/f'S2_config_pvalues_{family}.csv')
        for method in ['AM2','Bonf']:
            p=g[f'p_{method}']; small=g.loc[p.idxmin()]; summary.append({'family':family,'method':method,'n_configs':len(g),'n_computed':int(p.notna().sum()),'raw_005':int((p<=.05).sum()),'raw_001':int((p<=.01).sum()),'Holm_005':int(g[f'{method}_Holm_family_reject'].sum()),'BY_005':int(g[f'{method}_BY_family_reject'].sum()),'combined_Holm_005':int(g[f'{method}_Holm_combined_reject'].sum()),'combined_BY_005':int(g[f'{method}_BY_combined_reject'].sum()),'raw_fraction_005':float((p<=.05).sum()/p.notna().sum()),'smallest_p':float(small[f'p_{method}']),'smallest_config':small.config})
    summary=pd.DataFrame(summary); cout(summary,DEST/'S2_summary.csv'); focus=allrows[(allrows.family=='attribute')&(allrows.dataset=='uci_dropout')&(allrows.generator=='mst')&(allrows.sensitive_attr=='Nacionality')]; cout(focus,DEST/'S2_Nacionality_focus.csv')
    jout({'n_configs':len(allrows),'n_memorization':int(allrows.family.eq('memorization').sum()),'n_attribute':int(allrows.family.eq('attribute').sum()),'n_cells_memorization':int(allrows[allrows.family=='memorization'].n_cells.sum()),'n_cells_attribute':int(allrows[allrows.family=='attribute'].n_cells.sum()),'max_identity_abs_error':float(allrows.identity_max_abs_error.max()),'max_T3_mean_abs_error':float(allrows.observed_abs_error.max()),'master_seed':MASTER,'B_per_seed':10000,'scope':'Only configuration cross-seed p-values are replaced; per-cell statistics, per-cell tests and pooled thresholds are untouched'},DEST/'S2_validation.json'); print(summary.to_string(index=False),flush=True); print(focus.to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--family',choices=['memorization','attribute']); parser.add_argument('--finalize',action='store_true'); args=parser.parse_args()
    if args.finalize: finalize()
    else: worker(args.family)
