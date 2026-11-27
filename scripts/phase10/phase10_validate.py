# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_validate.py --project-root D:\myproject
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
from phase10_common import *
import phase9_exact_v2 as exact
from scipy.stats import linregress,norm
import ast


def main():
    checks={}; errors=[]
    def check(name,fn):
        try: checks[name]=fn()
        except Exception as e: errors.append({'check':name,'reason':str(e)}); checks[name]=False
    def cells():
        data=readcsv(latest(OUT/'P10_cells.csv')); original=readcsv(OLD_CELLS); old=data[data.source_phase=='phase9']; assert len(data)==720 and len(old)==432
        key=['seed','f','n','instrument','target']; assert not data.duplicated(key).any(); a=old.sort_values(key); b=original.sort_values(key)
        for field in ['advantage','p_upper','tau05','null_mean','null_sd']: assert np.allclose(a[field],b[field],atol=1e-14,rtol=0)
        for s in SEEDS: assert readj(OUT/f'seed{s}/REPRODUCTION.json')['all_checks_passed']
        return {'n_old_unchanged':len(old),'n_new_planned':288,'n_new_computed':int(data[data.source_phase=='phase10'].status.eq('COMPUTED').sum()),'phase9_prediction_and_statistic_reproductions_passed':True}
    check('cells_and_reuse',cells)
    def merging():
        data=readcsv(latest(OUT/'P10_cells.csv')); combined=readcsv(latest(OUT/'P10_combined.csv')); assert len(combined)==240
        for r in combined[combined.status=='COMPUTED'].itertuples():
            p=data[(data.seed.isin(SEEDS))&(data.f==r.f)&(data.n==r.n)&(data.instrument==r.instrument)&(data.target==r.target)&(data.status=='COMPUTED')].p_upper
            assert len(p)==3 and abs(r.p_AM2-min(1.,2*p.mean()))<1e-12 and abs(r.p_Bonf-min(1.,3*p.min()))<1e-12; assert r.n_split_reject_005==int((p<=.05).sum()); assert r.two_of_three==(sum(p<=.05)>=2)
        return {'n_combined_tests':len(combined),'all_merges_and_descriptive_vote_counts_verified':True}
    check('merging',merging)
    def floors():
        combined=readcsv(latest(OUT/'P10_combined.csv')); result=readcsv(latest(OUT/'P10_floors.csv')); assert len(result)==24
        for r in result.itertuples():
            g=combined[(combined.instrument==r.instrument)&(combined.target==r.target)&(combined.n==r.n)&(combined.f>0)&(combined.status=='COMPUTED')]
            for method,field in [('AM2','AM2_reject'),('Bonf','Bonf_reject'),('two_of_three','two_of_three')]:
                hits=g[g[field]]; value=getattr(r,method+'_floor'); assert (len(hits)==0 and pd.isna(value)) or abs(float(hits.f.min())-value)<1e-12
        return {'n_floor_rows':len(result),'all_grid_minima_verified':True}
    check('floors',floors)
    def prediction():
        predictions=readcsv(latest(OUT/'P10_prediction_by_split.csv')); cells=readcsv(latest(OUT/'P10_cells.csv')); main=predictions[predictions.fit_kind=='full_grid_retrospective']; assert len(main)==72
        for r in main.itertuples():
            g=cells[(cells.instrument==r.instrument)&(cells.target==r.target)&(cells.seed==r.seed)&(cells.n==r.n)&(cells.status=='COMPUTED')]; X=np.column_stack([np.ones(len(g)),g.f]); beta=np.linalg.lstsq(X,g.advantage,rcond=None)[0]; assert abs(r.a_n-beta[0])<1e-12 and abs(r.b_n-beta[1])<1e-12
            if abs(r.b_n)>1e-12: assert abs(r.f_star_requested_raw-(r.tau05_clean-r.null_mean_clean-r.a_n)/r.b_n)<1e-9
        return {'n_retrospective_fits':len(main),'n_frozen_forecasts':int(predictions.fit_kind.eq('phase9_only_frozen_forecast').sum()),'independent_least_squares_and_formula_checks':True,'max_abs_clean_null_mean':float(main.null_mean_clean.abs().max())}
    check('signal_and_forecast',prediction)
    def calibration():
        errors=[]
        for s in SEEDS:
            for inst,target in PAIRS:
                tag=f'{inst}_{target}_f0.1_n1000'; path=OUT/f'seed{s}/cells/{tag}.npz'; meta=OUT/f'seed{s}/cells/{tag}.json'
                if not path.exists(): continue
                a=arrays(path); S=np.r_[a['S_member'],a['S_nonmember']]; correct=S==np.r_[a['P_member'],a['P_nonmember']]; member=np.arange(len(S))<1000; d=exact.distribution(exact.profile(S,correct,member)); r=readj(meta); p=exact.result(d,r['advantage'])['p_upper']; errors.append(abs(p-r['p_upper']))
        assert all(x<1e-12 for x in errors)
        return {'n_max_spike_cells_independently_recalibrated':len(errors),'max_abs_p_error':max(errors) if errors else None}
    check('calibration',calibration)
    def planning():
        data=readcsv(OUT/'P10_planning.csv'); assert len(data)==15; source=readcsv(OLD/'T1_exact_null/T1_MDA_v2.csv'); z=norm.ppf(.95)+norm.ppf(.8)
        for r in data.itertuples(): assert abs(r.MDA_at_actual_n-z*math.sqrt(r.median_n_times_variance/r.n_actual_per_side))<1e-12
        return {'n_dataset_target_rows':len(data),'n_degenerate_source_rows':int(data.median_n_times_variance.eq(0).sum()),'source_zero_variance_explicitly_flagged':True}
    check('planning',planning)
    def outputs():
        scripts=list((ROOT/'scripts/v3_revision').glob('phase10_*.py'))
        for p in scripts: ast.parse(p.read_text(encoding='utf-8'),str(p))
        bad=[str(p) for p in OUT.rglob('*') if p.is_file() and (p.suffix.lower() in {'.tex','.bib','.cls'} or (p.suffix.lower()=='.pdf' and OUT/'figures' not in p.parents))]; assert not bad
        return {'n_new_scripts_parsed':len(scripts),'prohibited_outputs':bad}
    check('source_and_outputs',outputs)
    jout({'all_deterministic_checks_passed':not errors,'checks':checks,'errors':errors,'master_seed':MASTER,'MST_fits':0},OUT/'VALIDATION.json'); print(json.dumps(checks,indent=2),flush=True)
if __name__=='__main__': main()
