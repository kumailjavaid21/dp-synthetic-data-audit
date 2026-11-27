# Produces: outputs_v3/phase8/; original algorithms retained.
# Run: python scripts/phase8/phase8_validate.py --project-root D:\myproject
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
from phase8_common import *
from phase8_s2 import get_plan, AGE
from phase5_defs import load_defs
from scipy.stats import false_discovery_control


def close(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    assert a.shape==b.shape and np.allclose(a,b,atol=1e-12,rtol=0), (a,b)


def independent_holm(p):
    p=np.asarray(p,float); order=np.argsort(p); answer=np.empty(len(p)); previous=0.
    for rank,j in enumerate(order):
        previous=max(previous,(len(p)-rank)*p[j]); answer[j]=min(1.,previous)
    return answer


def merge_check(result,seeds,keycols):
    for r in result.itertuples():
        if getattr(r,'status','COMPUTED')!='COMPUTED': continue
        g=seeds
        for k in keycols: g=g[g[k]==getattr(r,k)]
        assert len(g)==r.S
        close([r.p_AM2,r.p_Bonf],[min(1.,2*sum(g.p_s)/len(g)),min(1.,len(g)*min(g.p_s))])
    close(seeds.p_s,(1+seeds.ge_count)/(seeds.B+1))
    assert (seeds.identity_abs_error<1e-9).all()


def direct_stat(S,correct,m):
    scores=[]
    for side in [m,~m]:
        recalls=[]
        for label in np.unique(S[side]):
            chosen=side & (S==label)
            recalls.append(np.count_nonzero(correct[chosen])/np.count_nonzero(chosen))
        scores.append(sum(recalls)/len(recalls))
    return scores[0]-scores[1]


def direct_draw_check(cells,strata,checkpoint,seed_value):
    a=arrays(checkpoint,['configs','draws','dynamic']); member=np.asarray(cells[0]['member'],bool)
    # Engine draws in blocks of 250. Reproduce the first block, then evaluate
    # six relabelings through explicit per-record balanced-accuracy arithmetic.
    mask=masks(member,np.asarray(strata),np.random.default_rng(seed_value),250).astype(bool)
    error=0.
    for k in range(6):
        for cls in np.unique(strata):
            ix=np.asarray(strata)==cls
            assert member[ix].sum()==mask[k,ix].sum()
        for j,cfg in enumerate(a['configs']):
            values=[direct_stat(np.asarray(r['S']),np.asarray(r['correct'],bool),mask[k]) for r in cells if r['config']==cfg]
            error=max(error,abs(sum(values)/len(values)-a['draws'][k,j]))
    assert error<1e-9,error
    return {'max_direct_draw_abs_error':error,'dynamic_class_denominators':bool(a['dynamic']),'n_draws_checked':6,'n_cells':len(cells),'n_config_columns':len(a['configs'])}


def main():
    checks={}; allconfigs=[]
    for family,n,ncells in [('memorization',82,1799),('attribute',49,986)]:
        result=readcsv(OUT/f'S2_config/S2_config_pvalues_{family}.csv'); seeds=readcsv(OUT/f'S2_config/S2_seed_pvalues_{family}.csv')
        plan,old,_=get_plan(family)
        assert len(result)==n and int(result.n_cells.sum())==ncells and result.status.eq('COMPUTED').all()
        assert set(result.config)==set(old.config) and len(plan)==ncells
        assert (result.observed_abs_error<1e-9).all()
        merge_check(result,seeds,['config'])
        assert (seeds.B==10000).all() and seeds.derived_seed.notna().all()
        assert len(readcsv(OUT/f'S2_config/S2_missing_cache_{family}.csv'))==0
        assert len(readcsv(OUT/f'S2_config/S2_failures_{family}.csv'))==0
        for method in ['AM2','Bonf']:
            close(result[f'{method}_Holm_family_p'],independent_holm(result[f'p_{method}']))
            close(result[f'{method}_BY_family_p'],false_discovery_control(result[f'p_{method}'].to_numpy(),method='by'))
            for adj in ['Holm','BY']: assert np.array_equal(result[f'{method}_{adj}_family_reject'],result[f'{method}_{adj}_family_p']<=.05)
        checks[family]={'n_configs':n,'n_cells':ncells,'n_seed_tests':len(seeds),'same_old_configurations_and_cells':True,'merge_and_family_adjustments_verified':True}
        allconfigs.append(result)
    both=pd.concat(allconfigs,ignore_index=True)
    for method in ['AM2','Bonf']:
        close(both[f'{method}_Holm_combined_p'],independent_holm(both[f'p_{method}']))
        close(both[f'{method}_BY_combined_p'],false_discovery_control(both[f'p_{method}'].to_numpy(),method='by'))
        for adj in ['Holm','BY']: assert np.array_equal(both[f'{method}_{adj}_combined_reject'],both[f'{method}_{adj}_combined_p']<=.05)
    checks['combined_131_adjustments_verified']=True
    # Validate the difficult legacy coded-label case against direct arithmetic.
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----')
    for family,target in [('memorization','Nacionality'),('attribute','Course')]:
        plan,_,_=get_plan(family); ds='uci_dropout'; s=11; g=plan[(plan.dataset==ds)&(plan.sensitive_attr==target)&(plan.seed==s)]
        tr,te=C['splits'](ds,s); strata=np.r_[C['label_str'](tr,target),C['label_str'](te,target)].astype(str); cells=[]
        for r in g.itertuples():
            a=arrays(r.cache_path,['S','correct','member','observed']); cells.append(dict(config=r.config,**a))
        checks[f'direct_S2_{family}_{target}']=direct_draw_check(cells,strata,OUT/f'S2_config/checkpoints/{family}__{ds}__{target}__seed{s}.npz',seed('S2',family,ds,target,s))
    gresult=readcsv(OUT/'S3_injection/S3_group_pvalues.csv'); gs=readcsv(OUT/'S3_injection/S3_seed_pvalues.csv'); merge_check(gresult,gs,['group_id','instrument'])
    assert len(gresult)==42 and len(gs)==105 and (gresult.status=='COMPUTED').sum()==35
    assert len(gresult[(gresult.status=='COMPUTED')&(gresult['mode']=='control')])==15
    assert ((gresult.status!='COMPUTED')==(gresult.dataset.eq('uci_heart_disease') & gresult.instrument.eq('attr'))).all()
    metadata=readcsv(latest(ROOT/'outputs_v3/phase6/CELL_SCORES.csv')); max_p_err=0.
    for (ds,s),g in metadata.groupby(['dataset','seed']):
        a=arrays(OUT/f'S3_injection/checkpoints/{ds}_seed{int(s)}.npz',['configs','observed','draws']); positions={c:j for j,c in enumerate(a['configs'])}
        for (group,inst),release in g.groupby(['group_id','instrument']):
            ix=[positions[c] for c in release.cell_id]; observed=max(a['observed'][ix]); perdraw=a['draws'][:,ix].max(axis=1)
            count=np.count_nonzero((perdraw>observed)|np.isclose(perdraw,observed,atol=1e-12,rtol=0)); actual=(1+count)/10001
            row=gs[(gs.group_id==group)&(gs.instrument==inst)&(gs.seed==s)].iloc[0]
            max_p_err=max(max_p_err,abs(actual-row.p_s)); assert count==row.ge_count
    checks['S3_all_105_seed_max_reselections_verified']={'max_p_abs_error':max_p_err,'n_groups_computed':35,'n_controls':15,'heart_attribute_quarantined':7}
    ds='uci_heart_disease'; s=11; g=metadata[(metadata.dataset==ds)&(metadata.seed==s)]; cells=[]
    for r in g.itertuples():
        a=arrays(r.perrecord_path,['S','correct','member','observed']); cells.append(dict(config=r.cell_id,**a))
    strata=arrays(ROOT/f'outputs_v3/phase6/joint_nulls/{ds}_seed{s}.npz',['strata'])['strata']
    checks['direct_S3_joint_profile']=direct_draw_check(cells,strata,OUT/f'S3_injection/checkpoints/{ds}_seed{s}.npz',seed('S3',ds,s,'joint_profile'))
    result=readcsv(OUT/'S4_replication/S4_tests.csv'); ss=readcsv(OUT/'S4_replication/S4_seed_pvalues.csv'); merge_check(result,ss,['target'])
    assert len(result)==2 and len(ss)==10 and set(result.target)=={'Nacionality','Course'} and (result.S==5).all()
    assert dict(zip(result.target,result.n_cells))=={'Course':25,'Nacionality':13}
    assert (ss.B==20000).all() and (result.observed_abs_error<1e-9).all()
    panel=readcsv(latest(ROOT/'outputs_v3/phase7/C_replicate/C_new_seed_cells.csv')); s=226933; target='Course'
    g=panel[(panel.generator=='mst')&(panel.instrument=='attribute')&(panel.status=='evaluated')&(panel.target==target)&(panel.seed==s)]; cells=[]
    for r in g.itertuples():
        a=arrays(r.cache_path,['S','P','member','true_sensitive','observed']); strata=a['true_sensitive']; cells.append({'config':target,'S':a['S'],'correct':a['S']==a['P'],'member':a['member'],'observed':a['observed']})
    checks['direct_S4_fresh_Course']=direct_draw_check(cells,strata,OUT/f'S4_replication/checkpoints/{target}_seed{s}.npz',seed('S4','uci_dropout',target,s))
    checks['S4_same_13_and_25_cells_five_seeds_merge_verified']=True
    prohibited=[str(p) for p in OUT.rglob('*') if p.is_file() and p.suffix.lower() in {'.tex','.bib','.cls','.pdf'}]
    assert not prohibited
    checks['prohibited_output_files']=prohibited
    jout({'all_checks_passed':True,'master_seed':MASTER,'checks':checks,'rescores':0,'attacker_refits':0,'generator_training_or_release_generation':0},OUT/'VALIDATION.json')
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__': main()
