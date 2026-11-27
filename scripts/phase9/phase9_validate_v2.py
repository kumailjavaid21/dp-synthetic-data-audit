# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_validate_v2.py --project-root D:\myproject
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
from phase9_design import multivariate
from scipy.stats import binomtest
import ast


def main():
    checks={}; errors=[]
    def check(name,fn):
        try: checks[name]=fn()
        except Exception as e: errors.append({'check':name,'reason':str(e)}); checks[name]=False
    def t1():
        a=readj(OUT/'T1_exact_null/T1_AUDIT.json'); assert a['all_checks_passed']; assert len(readcsv(OUT/'T1_exact_null/T1_finer_strata.csv'))==0
        df=readcsv(latest(OUT/'T1_exact_null/T1_cells_exact.csv')); ev=df[df.status=='COMPUTED']; assert len(df)==2785 and len(ev)==2706 and ev.family.eq('attribute').sum()==986
        assert np.isfinite(ev.p_upper).all() and (ev.p_lower>=-1e-12).all() and (ev.p_upper<=1+1e-12).all() and (ev.p_lower<=ev.p_upper+1e-12).all(); assert np.allclose(ev.pmf_mass,1,atol=1e-12,rtol=0)
        return {'n_all_cells':len(df),'n_fixed_cells':len(ev),'n_dynamic_excluded':79,'n_fixed_finer_strata':0,'small_sample_exhaustive_validated':True}
    check('T1',t1)
    def t2():
        cells=readcsv(latest(OUT/'T2_bigdata/T2_cells.csv')); result=readcsv(latest(OUT/'T2_bigdata/T2_detection_matrix.csv')); assert len(cells)==432
        for s in [101,202,303]:
            a=arrays(OUT/f'T2_bigdata/seed{s}/splits.npz'); assert len(a['training_source_ids'])==200000 and len(a['test_source_ids'])==113646
            assert len(set(a['training_source_ids'])&set(a['test_source_ids']))==0 and len(np.unique(a['member_eval_order']))==200000 and len(np.unique(a['nonmember_eval_order']))==113646
        for r in result[result.status=='COMPUTED'].itertuples():
            g=cells[(cells.f==r.f)&(cells.n==r.n)&(cells.instrument==r.instrument)&(cells.target==r.target)&(cells.status=='COMPUTED')]; assert len(g)==3
            assert abs(r.p_AM2-min(1.,2*g.p_upper.mean()))<1e-12 and abs(r.p_Bonf-min(1.,3*g.p_upper.min()))<1e-12
        return {'n_cells':len(cells),'n_combined_computed':int(result.status.eq('COMPUTED').sum()),'nested_order_and_pool_disjointness_verified':True,'merging_verified':True}
    check('T2',t2)
    def sampler():
        rng=np.random.default_rng(seed('VALIDATION_multivariate')); c=np.tile(np.array([4,7,9]),(10000,1)); x=multivariate(c,6,rng); assert np.all(x.sum(1)==6) and np.all(x<=c)
        mean=6*4/20; variance=6*(4/20)*(1-4/20)*14/19; assert abs(x[:,0].mean()-mean)<6*math.sqrt(variance/len(x))
        return {'draws':len(x),'fixed_size_and_finite_population_constraints_verified':True,'first_marginal_mean_agrees_6MCSE':True}
    check('joint_sampler',sampler)
    def t3():
        rates=readcsv(latest(OUT/'T3_nullsim/T3_rejection_rates.csv')); assert len(rates)==768
        for p in (OUT/'T3_nullsim/checkpoints').glob('*.json'):
            m=readj(p); a=arrays(m['checkpoint']); assert int(a['R'])==2000 and int(a['B'])==999
            assert np.allclose(a['p_AM2'],np.minimum(1.,2*a['p_seed'].mean(1)),atol=1e-12,rtol=0); assert np.allclose(a['p_Bonf'],np.minimum(1.,5*a['p_seed'].min(1)),atol=1e-12,rtol=0)
            q=rates[(rates.dataset==m['dataset'])&(rates.generator==m['generator'])&(rates.epsilon==m['epsilon'])&(rates.instrument==m['instrument'])&(rates.target==m['target'])&(rates.design==m['design'])&(rates.h==m['h'])]
            for r in q.itertuples():
                field={'AM2':'p_AM2','Bonferroni':'p_Bonf','joint_design':'p_joint','independent_seed_mean':'p_independent'}[r.method]; count=int((a[field]<=r.alpha).sum()); assert count==r.n_reject
                ci=binomtest(count,2000).proportion_ci(confidence_level=.95,method='exact'); assert abs(ci.low-r.CP95_low)<1e-10 and abs(ci.high-r.CP95_high)<1e-10
        return {'n_factorial_cases':96,'n_method_alpha_rows':len(rates),'merging_counts_CP_intervals_verified':True}
    check('T3',t3)
    def t4():
        gate=readcsv(latest(OUT/'T4_jointtest/T4_calibration.csv')); groups=readcsv(latest(OUT/'T4_jointtest/T4_injection.csv')); assert len(gate)==192 and len(groups)==42
        allpass=bool(gate.gate_pass.all())
        for r in groups[groups.p_joint.notna()].itertuples():
            assert abs(r.p_joint-(1+r.ge_count)/5000)<1e-12
            if r.status=='ACCEPTED': assert allpass
        reproduced=readcsv(latest(OUT/'T4_jointtest/T4_reproduction.csv')); ev=reproduced[reproduced.status=='COMPUTED']; assert (ev.abs_error<1e-9).all()
        return {'n_gate_rows':len(gate),'gate_pass':allpass,'n_groups':len(groups),'n_scored_targets_reproduced':len(ev),'max_observation_abs_error':float(ev.abs_error.max())}
    check('T4',t4)
    def t5():
        result=readcsv(latest(OUT/'T5_runtime/T5_runtime.csv')); agreement=readcsv(latest(OUT/'T5_runtime/T5_agreement.csv')); ev=result[result.status=='COMPUTED']; assert len(result)==24
        assert (ev.peak_working_set_bytes>0).all() and (ev.seconds>=0).all()
        return {'n_rows':len(result),'n_computed':len(ev),'all_reported_p_agreement_checks':bool(agreement.p_inside_exact_interval_plus_4MCSE.all()),'all_reported_mean_agreement_checks':bool(agreement.MC_mean_within_4SE.all())}
    check('T5',t5)
    def sources():
        scripts=[p for p in (ROOT/'scripts/v3_revision').glob('phase9_*.py') if p.name!='phase9_pipeline_v6.py']
        for p in scripts: ast.parse(p.read_text(encoding='utf-8'),str(p))
        bad=[str(p) for p in OUT.rglob('*') if p.is_file() and (p.suffix.lower() in {'.tex','.bib','.cls'} or (p.suffix.lower()=='.pdf' and OUT/'figures' not in p.parents))]; assert not bad
        for stem in ['fig_scale_law','fig_multisplit_fpr','fig_pvalue_shift','fig_runtime']:
            for ext in ['.pdf','.png','.eps','_source.csv']: assert (OUT/'figures'/(stem+ext)).exists()
        return {'n_new_python_scripts_parsed':len(scripts),'superseded_non_executable_source':['phase9_pipeline_v6.py: indentation error, never executed, preserved under no-overwrite rule'],'prohibited_outputs':bad,'all_figure_formats_and_source_tables_present':True}
    check('outputs_and_syntax',sources)
    result={'all_deterministic_checks_passed':not errors,'checks':checks,'errors':errors,'master_seed':MASTER}; jout(result,OUT/'VALIDATION.json'); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
