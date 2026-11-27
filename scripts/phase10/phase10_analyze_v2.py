# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_analyze_v2.py --project-root D:\myproject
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
from scipy.stats import linregress,norm


def display_floor(g,field):
    positive=g[g.f>0].sort_values('f'); hits=positive[(positive.status=='COMPUTED')&positive[field]]
    if len(hits):
        value=float(hits.f.min()); lower=positive[positive.f<value]; complete=lower.status.eq('COMPUTED').all(); return value,(f'{value:g}' if complete else f'INCOMPLETE: smallest observed {value:g}'),bool(complete)
    complete=positive.status.eq('COMPUTED').all(); return np.nan,('NONE ≤ 0.10' if complete else 'NOT COMPUTED: incomplete grid'),bool(complete)


def seed_floor(g):
    positive=g[g.f>0].sort_values('f'); hits=positive[(positive.status=='COMPUTED')&(positive.p_upper<=.05)]
    if len(hits):
        value=float(hits.f.min()); lower=positive[positive.f<value]; return value,('DETECTED' if lower.status.eq('COMPUTED').all() else 'INCOMPLETE')
    return np.nan,('NONE ≤ 0.10' if positive.status.eq('COMPUTED').all() else 'NOT COMPUTED: incomplete grid')


def fit_forecast(g,fit_kind):
    clean=g[g.f==0].iloc[0]; valid=g[g.status=='COMPUTED']; observed,status=seed_floor(g); fit=linregress(valid.f,valid.advantage) if len(valid)>=2 else None
    if fit is None: return {'fit_kind':fit_kind,'status':'NOT COMPUTED: fewer than two evaluable fractions'}
    b=float(fit.slope); a=float(fit.intercept); point=float((clean.tau05-clean.null_mean-a)/b) if abs(b)>1e-12 else np.nan; conservative=float((clean.tau05_upper-clean.null_mean-a)/b) if abs(b)>1e-12 else np.nan; corrected=float((clean.tau05-a)/b) if abs(b)>1e-12 else np.nan; usable=max(0.,point) if b>1e-12 and np.isfinite(point) else np.nan; grid=sorted(g[g.f>0].f.unique()); crossings=[f for f in grid if a+b*f>=clean.tau05-clean.null_mean]; predicted_grid=min(crossings) if crossings else np.nan; prior=max([0.]+[float(f) for f in grid if pd.notna(observed) and f<observed]); bracket=(prior-1e-12<=usable<=observed+1e-12) if pd.notna(observed) and np.isfinite(usable) else False
    return {'fit_kind':fit_kind,'a_n':a,'b_n':b,'R_squared':fit.rvalue**2,'n_fit_fractions':len(valid),'tau05_clean':clean.tau05,'tau05_upper_clean':clean.tau05_upper,'null_mean_clean':clean.null_mean,'null_sd_clean':clean.null_sd,'f_star_requested_raw':point,'f_star_nonnegative':usable,'f_star_conservative':conservative,'f_star_correct_raw_centering':corrected,'f_star_centering_difference':point-corrected,'predicted_grid_floor':predicted_grid,'observed_split_floor':observed,'observed_split_floor_status':status,'predicted_over_observed':usable/observed if pd.notna(observed) and np.isfinite(usable) else np.nan,'previous_tested_f':prior,'prediction_in_observed_grid_bracket':bracket,'status':'DEFINED' if b>1e-12 else 'NONPOSITIVE OR NUMERICALLY ZERO SLOPE: no increasing-dose floor formula','fit_complete':len(valid)==10,'forecast_no_detection_to_0p10':not bool(crossings)}


def agreements(frame):
    rows=[]
    for (kind,inst,target),g in frame.groupby(['fit_kind','instrument','target'],dropna=False):
        paired=g[g.observed_split_floor.notna()&np.isfinite(g.f_star_nonnegative)&g.fit_complete]; censored=g[g.observed_split_floor_status=='NONE ≤ 0.10']; corr=float(paired.f_star_nonnegative.corr(paired.observed_split_floor)) if len(paired)>=2 and paired.f_star_nonnegative.nunique()>1 and paired.observed_split_floor.nunique()>1 else np.nan
        rows.append({'fit_kind':kind,'instrument':inst,'target':target,'n_rows':len(g),'n_valid_uncensored_pairs':len(paired),'correlation':corr,'median_predicted_over_observed':float(paired.predicted_over_observed.median()) if len(paired) else np.nan,'grid_bracket_match_fraction':float(paired.prediction_in_observed_grid_bracket.mean()) if len(paired) else np.nan,'n_observed_censored':len(censored),'n_censor_forecasts_agree':int(censored.forecast_no_detection_to_0p10.sum()),'n_nonpositive_slopes':int((g.b_n<=1e-12).sum()),'metric_note':'Only complete, positive-slope, uncensored pairs enter correlation/ratio; all rows and censoring retained in prediction table'})
    return pd.DataFrame(rows)


def main():
    old=readcsv(OLD_CELLS); old['source_phase']='phase9'; old['source_file']=str(OLD_CELLS); rows=[]
    for s in SEEDS:
        for inst,target in PAIRS:
            for f in FRACS:
                for n in SIZES:
                    path=OUT/f'seed{s}/cells/{inst}_{target}_f{f}_n{n}.json'
                    if path.exists(): row=readj(path); row['source_file']=str(path)
                    else: row={'seed':s,'f':f,'n':n,'instrument':inst,'target':target,'status':'NOT COMPUTED','reason':'Missing checkpoint: worker failed or the global time cap was reached','source_file':''}
                    row['source_phase']='phase10'; rows.append(row)
    new=pd.DataFrame(rows); cout(new,OUT/'P10_new_cells.csv'); cells=pd.concat([old,new],ignore_index=True); cells['phase10_master_seed']=MASTER; cells['dataset']='acs_pums_large'; cells['generator']='mst'; cells['epsilon']=1.; cout(cells,OUT/'P10_cells.csv'); combined=[]
    for (inst,target,f,n),g in cells.groupby(['instrument','target','f','n'],sort=True):
        valid=g[(g.status=='COMPUTED')&g.p_upper.notna()]; complete=len(valid)==3; p=valid.p_upper.to_numpy(); am=min(1.,2*p.mean()) if complete else np.nan; bf=min(1.,3*p.min()) if complete else np.nan; count=int((p<=.05).sum()); r={'instrument':inst,'target':target,'f':f,'n':n,'S':len(valid),'p_AM2':am,'p_Bonf':bf,'n_split_reject_005':count,'AM2_reject':bool(am<=.05) if complete else False,'Bonf_reject':bool(bf<=.05) if complete else False,'two_of_three':count>=2 if complete else False,'status':'COMPUTED' if complete else 'NOT COMPUTED: incomplete evaluable splits'}
        for x in valid.itertuples(): r[f'p_seed{x.seed}']=x.p_upper
        combined.append(r)
    combined=pd.DataFrame(combined); cout(combined,OUT/'P10_combined.csv'); floors=[]
    for (inst,target,n),g in combined.groupby(['instrument','target','n'],sort=True):
        row={'instrument':inst,'target':target,'n':n,'n_evaluable_positive_f':int(((g.f>0)&(g.status=='COMPUTED')).sum())}
        for method,field in [('AM2','AM2_reject'),('Bonf','Bonf_reject'),('two_of_three','two_of_three')]: value,text,complete=display_floor(g,field); row[method+'_floor']=value; row[method+'_floor_text']=text; row[method+'_floor_certified_on_tested_grid']=complete
        floors.append(row)
    floors=pd.DataFrame(floors); cout(floors,OUT/'P10_floors.csv'); fits=[]
    for (inst,target,s,n),g in cells.groupby(['instrument','target','seed','n'],sort=True): fits.append(dict(instrument=inst,target=target,seed=s,n=n,**fit_forecast(g,'full_grid_retrospective')))
    frozen=readcsv(OUT/'FROZEN_PHASE9_FORECAST.csv')
    for r in frozen.itertuples():
        g=cells[(cells.instrument==r.instrument)&(cells.target==r.target)&(cells.seed==r.seed)&(cells.n==r.n)]; observed,status=seed_floor(g); grid=sorted(g[g.f>0].f.unique()); point=r.f_star_requested; usable=max(0.,point) if r.b_n>1e-12 and np.isfinite(point) else np.nan; prior=max([0.]+[float(f) for f in grid if pd.notna(observed) and f<observed]); crossings=[f for f in grid if r.a_n+r.b_n*f>=r.tau05_clean-r.null_mean_clean]
        fits.append({'instrument':r.instrument,'target':r.target,'seed':r.seed,'n':r.n,'fit_kind':'phase9_only_frozen_forecast','a_n':r.a_n,'b_n':r.b_n,'R_squared':r.R_squared,'n_fit_fractions':r.n_fit_fractions,'tau05_clean':r.tau05_clean,'tau05_upper_clean':r.tau05_upper_clean,'null_mean_clean':r.null_mean_clean,'null_sd_clean':r.null_sd_clean,'f_star_requested_raw':point,'f_star_nonnegative':usable,'f_star_conservative':(r.tau05_upper_clean-r.null_mean_clean-r.a_n)/r.b_n if r.b_n>1e-12 else np.nan,'f_star_correct_raw_centering':(r.tau05_clean-r.a_n)/r.b_n if r.b_n>1e-12 else np.nan,'f_star_centering_difference':-r.null_mean_clean/r.b_n if r.b_n>1e-12 else np.nan,'predicted_grid_floor':min(crossings) if crossings else np.nan,'observed_split_floor':observed,'observed_split_floor_status':status,'predicted_over_observed':usable/observed if pd.notna(observed) and np.isfinite(usable) else np.nan,'previous_tested_f':prior,'prediction_in_observed_grid_bracket':bool(prior-1e-12<=usable<=observed+1e-12) if pd.notna(observed) and np.isfinite(usable) else False,'status':('DEFINED' if r.b_n>1e-12 else 'NONPOSITIVE OR NUMERICALLY ZERO SLOPE'),'fit_complete':True,'forecast_no_detection_to_0p10':not bool(crossings)})
    fits=pd.DataFrame(fits); cout(fits,OUT/'P10_prediction_by_split.csv'); agreement=agreements(fits); cout(agreement,OUT/'P10_prediction_agreement.csv'); slopes=[]
    for (inst,target,s),g in fits[fits.fit_kind=='full_grid_retrospective'].groupby(['instrument','target','seed']):
        mean=float(g.b_n.mean()); slopes.append({'instrument':inst,'target':target,'seed':s,'b_min':g.b_n.min(),'b_max':g.b_n.max(),'b_mean':mean,'b_CV':g.b_n.std(ddof=1)/abs(mean) if abs(mean)>1e-12 else np.nan,'all_slopes_positive':bool((g.b_n>1e-12).all()),'median_linear_R_squared':g.R_squared.median(),'interpretation':'Descriptive variation across nested n, not an independence-based slope test'})
    cout(pd.DataFrame(slopes),OUT/'P10_slope_vs_n.csv'); figure=[]; normal_AM2=[]
    for r in floors.itertuples():
        row=r._asdict()
        for kind,name in [('full_grid_retrospective','fitted'),('phase9_only_frozen_forecast','frozen')]:
            g=fits[(fits.instrument==r.instrument)&(fits.target==r.target)&(fits.n==r.n)&(fits.fit_kind==kind)]; positive=g[np.isfinite(g.f_star_nonnegative)]; row[name+'_n_valid_split_predictions']=len(positive); row[name+'_median_per_split_f_star']=float(positive.f_star_nonnegative.median()) if len(positive)==3 else np.nan
            grid=sorted(combined[combined.f>0].f.unique()); predicted=[]
            for f in grid:
                ps=norm.sf((g.a_n+g.b_n*f-g.null_mean_clean)/g.null_sd_clean); am=min(1.,2*float(np.mean(ps))); predicted.append((f,am)); normal_AM2.append({'instrument':r.instrument,'target':r.target,'n':r.n,'fit_kind':kind,'f':f,'p_AM2_normal_prediction':am,'assumption':'Linear fitted signal and clean-profile normal null; a level-matched secondary planning approximation'})
            found=[f for f,p in predicted if p<=.05]; row[name+'_AM2_normal_grid_floor']=min(found) if found else np.nan
        figure.append(row)
    cout(pd.DataFrame(figure),OUT/'P10_figure_source.csv'); cout(pd.DataFrame(normal_AM2),OUT/'P10_AM2_normal_prediction.csv'); clean=combined[(combined.f==0)&(combined.status=='COMPUTED')]; summary={'n_old_cells':len(old),'n_new_planned':len(new),'n_new_computed':int(new.status.eq('COMPUTED').sum()),'n_all_cells':len(cells),'n_combined':len(combined),'n_combined_computed':int(combined.status.eq('COMPUTED').sum()),'clean_combined_tests':len(clean),'clean_AM2_rejections':int(clean.AM2_reject.sum()),'clean_Bonf_rejections':int(clean.Bonf_reject.sum()),'clean_two_of_three_rejections':int(clean.two_of_three.sum()),'clean_individual_split_tests':int((cells.f==0).sum()),'clean_individual_split_rejections':int(((cells.f==0)&(cells.p_upper<=.05)).sum()),'max_abs_clean_null_mean':float(cells[cells.f==0].null_mean.abs().max()),'master_seed':MASTER,'MST_fits':0}; jout(summary,OUT/'RESULTS.json'); print(floors[['instrument','target','n','AM2_floor_text','Bonf_floor_text','two_of_three_floor_text']].to_string(index=False),flush=True); print(agreement.to_string(index=False),flush=True); print(summary,flush=True)
if __name__=='__main__': main()
