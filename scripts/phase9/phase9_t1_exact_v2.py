# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t1_exact_v2.py --project-root D:\myproject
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
from phase9_exact_v2 import *
from phase8_s2 import get_plan,AGE
from phase5_defs import load_defs
from scipy.stats import binom,linregress,t


def main():
    dest=OUT/'T1_exact_null'; ck=dest/'checkpoints_v2'; ck.mkdir(exist_ok=True); C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); rows=[]; classes=[]; t0=time.perf_counter()
    for family in ['attribute','memorization']:
        plan,_,_=get_plan(family)
        for (ds,target,s),g in plan.groupby(['dataset','sensitive_attr','seed'],sort=True):
            tag=f'{family}__{ds}__{target}__{int(s)}'; cp=ck/(tag+'.csv')
            if cp.exists(): rows.extend(readcsv(cp).to_dict('records')); classes.extend(readcsv(ck/(tag+'_classes.csv')).to_dict('records')); continue
            tr,te=C['splits'](ds,int(s)); strata=np.r_[C['label_str'](tr,target),C['label_str'](te,target)].astype(str)
            if (ds,target) in AGE: strata=np.r_[np.digitize(tr[target],C['AGE_EDGES']),np.digitize(te[target],C['AGE_EDGES'])].astype(str)
            batch=[]; cbatch=[]
            for r in g.itertuples():
                a=arrays(r.cache_path,['S','correct','member','observed']); S=a['S']; member=a['member'].astype(bool); correct=a['correct']; observed=float(a['observed'])
                key=f'{family}/{ds}/{r.generator}/{r.epsilon}/{int(s)}/{target}'
                base={'cell_id':key,'family':family,'dataset':ds,'generator':r.generator,'epsilon':r.epsilon,'seed':int(s),'target':target,'observed':observed,'n_eval_per_side':int(member.sum()),'cache_path':r.cache_path}
                dynamic=any(len(np.unique(S[strata==k]))>1 for k in np.unique(strata))
                if dynamic:
                    batch.append(dict(base,status='NOT COMPUTED',reason='Legacy scored labels cross the true-value permutation strata; class support and denominators are dynamic. Independent scored-class hypergeometric convolution would change the specified null.')); continue
                counts=profile(S,correct,member); d=distribution(counts); rr=result(d,observed); derived=seed('T1_MC',family,ds,r.generator,r.epsilon,int(s),target); B=10000
                dr=hyper_mc(counts,B,np.random.default_rng(derived)); p_mc=(1+np.count_nonzero((dr>observed)|np.isclose(dr,observed,atol=1e-12,rtol=0)))/(B+1); tau_mc=float(np.quantile(dr,.95)); lowrank=max(0,int(binom.ppf(.025,B,.95))-1); highrank=min(B-1,int(binom.ppf(.975,B,.95))); ordered=np.sort(dr); lo=float(ordered[lowrank]); hi=float(ordered[highrank]); variance=d['variance']
                row=dict(base,status='COMPUTED',reason='',**rr,null_mean=d['mean'],null_variance=variance,null_sd=math.sqrt(variance),K_m=d['K_m'],K_n=d['K_n'],support_method=d['mode'],support_error_bound=d['error'],pmf_mass=float(d['pmf'].sum()),normal_tau05=d['normal_tau05'],rare_variance_share=d['rare_variance']/variance if variance else 0.,n_rare_classes=d['n_rare_classes'],mc_tau05=tau_mc,mc_p=p_mc,mc_B=B,mc_seed=derived,mc_quantile95_low=lo,mc_quantile95_high=hi,tau_within_mc_quantile_CI=lo-d['error']-1e-12<=rr['tau05']<=hi+d['error']+1e-12,mc_reference='new independent sufficient-statistic Monte Carlo validation',stored_percell_tau05=np.nan,stored_percell_p=np.nan,stored_comparison_status='NOT COMPUTED: no matching stored cell-level membership-null tau/p in T2/T3 caches; pooled/configuration thresholds are different estimands',mc_mean=float(dr.mean()),mc_variance=float(dr.var(ddof=1)),calibration_seconds=time.perf_counter()-t0)
                batch.append(row)
                for k,c in enumerate(parameters(counts)):
                    cbatch.append({'cell_id':key,'class_index':k,'N':c['N'],'C':c['C'],'n_member':c['m'],'n_nonmember':c['n'],'variance':c['variance'],'variance_share':c['variance']/variance if variance else 0.,'N_lt_10':c['N']<10})
            cout(pd.DataFrame(batch),cp); cout(pd.DataFrame(cbatch,columns=['cell_id','class_index','N','C','n_member','n_nonmember','variance','variance_share','N_lt_10']),ck/(tag+'_classes.csv')); rows.extend(batch); classes.extend(cbatch)
            print('T1',tag,'cells',len(rows),'elapsed_s',round(time.perf_counter()-t0,1),flush=True)
    df=pd.DataFrame(rows); cout(df,dest/'T1_cells_exact.csv'); ev=df[df.status=='COMPUTED'].copy(); rare=pd.DataFrame(classes); cout(rare,dest/'T1_class_variance.csv')
    assert int(df.family.eq('attribute').sum())==986 and int(df.family.eq('memorization').sum())==1799
    assert len(ev[ev.family=='attribute'])==986
    val=[]
    for family,g in ev.groupby('family'):
        diff=(g.tau05-g.mc_tau05).abs(); normaldiff=(g.tau05-g.normal_tau05).abs()
        val.append({'family':family,'n_fixed_cells':len(g),'stored_tau_comparison':'NOT COMPUTED; no matching stored per-cell membership tau/p','validation_reference':'NEW independent B=10000 hypergeometric Monte Carlo','median_abs_tau_diff':diff.median(),'max_abs_tau_diff':diff.max(),'tau_correlation':g.tau05.corr(g.mc_tau05),'share_tau_within_MC_quantile_95_CI':g.tau_within_mc_quantile_CI.mean(),'median_abs_p_diff':(g.p_upper-g.mc_p).abs().median(),'max_abs_p_diff':(g.p_upper-g.mc_p).abs().max(),'share_mc_p_inside_bounds_plus_2SE':((g.mc_p >= g.p_lower-2*np.sqrt(g.mc_p*(1-g.mc_p)/g.mc_B)-1/g.mc_B)&(g.mc_p <= g.p_upper+2*np.sqrt(g.mc_p*(1-g.mc_p)/g.mc_B)+1/g.mc_B)).mean(),'normal_median_abs_tau_error':normaldiff.median(),'normal_max_abs_tau_error':normaldiff.max(),'normal_error_gt_20pct_cells':int((normaldiff>.2*g.tau05.abs().clip(lower=1e-6)).sum()),'n_fine_grid_cells':int(g.support_method.eq('bounded fine-grid convolution').sum()),'max_support_error_bound':g.support_error_bound.max()})
    val=pd.DataFrame(val); cout(val,dest/'T1_validation.csv'); largest=ev.nlargest(15,'tau05'); cout(largest[['cell_id','dataset','target','tau05','rare_variance_share','n_rare_classes','normal_tau05']],dest/'T1_rare_class.csv')
    slopes=[]
    for label,g in [('overall',ev)]+[(ds+'/'+target,g) for (ds,target),g in ev.groupby(['dataset','target'])]:
        g=g[(g.tau05>0)&(g.n_eval_per_side>0)]
        if g.n_eval_per_side.nunique()<2:
            slopes.append({'group':label,'n_cells':len(g),'n_distinct_n':g.n_eval_per_side.nunique(),'status':'NOT ESTIMABLE: evaluation size is constant within dataset/target'}); continue
        fit=linregress(np.log(g.n_eval_per_side),np.log(g.tau05)); width=t.ppf(.975,len(g)-2)*fit.stderr
        slopes.append({'group':label,'n_cells':len(g),'n_distinct_n':g.n_eval_per_side.nunique(),'slope':fit.slope,'ci95_low':fit.slope-width,'ci95_high':fit.slope+width,'r_squared':fit.rvalue**2,'status':'DESCRIPTIVE: cross-cell association confounds sample size with class/prediction profiles; cell-independent standard error'})
    cout(pd.DataFrame(slopes),dest/'T1_scale_law.csv'); mda=[]
    for (ds,target),g in ev.groupby(['dataset','target']):
        coefficient=float(np.median(g.null_variance*g.n_eval_per_side)); z=norm.ppf(.95)+norm.ppf(.8)
        for delta in [.01,.005,.0025]: mda.append({'dataset':ds,'target':target,'alpha':.05,'beta':.2,'target_MDA':delta,'median_n_times_variance':coefficient,'required_n_per_side':int(math.ceil(z*z*coefficient/delta**2)),'assumption':'class proportions, member/nonmember allocation ratio and correctness profile fixed; asymptotic inverse-n variance, not guaranteed finite-sample power'})
    cout(pd.DataFrame(mda),dest/'T1_MDA.csv')
    group=ev.assign(exceeds_cell_tau=ev.observed>ev.tau05_upper).groupby(['dataset','target','family']).agg(n_cells=('cell_id','size'),n_exceed=('exceeds_cell_tau','sum'),median_rare_variance_share=('rare_variance_share','median'),max_rare_variance_share=('rare_variance_share','max')).reset_index(); cout(group,dest/'T1_exceedance_vs_rare.csv')
    formula='A = sum_k [H_k/(K_m m_k) when m_k>0] - sum_k [(C_k-H_k)/(K_n n_k) when n_k>0]. Set a_k=1/(K_m m_k)+1/(K_n n_k), omitting absent-side terms; b_k=-C_k/(K_n n_k), likewise omitted when n_k=0. E(A)=sum(a_k m_k C_k/N_k+b_k); Var(A)=sum a_k^2 m_k (C_k/N_k)(1-C_k/N_k)(N_k-m_k)/(N_k-1). The supplied formula is the K_m=K_n=K, two-sided-class special case. One-sided classes can give a nonzero null mean. Class-conditional membership allocations are independent only for fixed-denominator scored classes aligned with the specified strata.'
    summary='# T9.1 exact conditional null\n\n'+formula+'\n\nSources: t2_attr_panel.py main hypergeometric loop; phase2c_C.py fast_balacc; phase8_engine.py fixed/dynamic branches. `T1_cells_exact.csv` retains every original cell and marks dynamic cells NOT COMPUTED instead of silently changing strata.\n\n'+table(val)+'\n\nConvolution uses rational support where its dense lattice fits 250,000 positions; otherwise it rounds each class contribution to a 1e-5 grid. The deterministic support error bound is K_active*grid/2. There is no Monte Carlo error in the convolution, but grid results are explicitly approximate. For at most two active class terms, tail probabilities use unrounded hypergeometric tail convolution to preserve ties. For higher-dimensional fine-grid cases, p_lower/p_upper and threshold bounds expose discretization error; use p_upper for conservative grid inference. Probabilities are floating-point, not symbolic rational probabilities.\n\nStored T2/T3 NPZs contain predictions/observations, not cell-specific null tau or p; original pooled and configuration quantities cannot serve as cell comparators. The reported numerical comparison instead uses newly generated B=10000 checks, identified per row. Stored-comparison requests remain NOT COMPUTED.\n\n'+table(pd.DataFrame(slopes))+'\n\nWithin-dataset/target scale slopes are not identifiable on this fixed-size grid. The overall regression is descriptive and cannot verify an inverse-square-root law. The closed form predicts SD proportional to n^(-1/2) only under stable class and correctness profiles. MDA uses alpha=.05 and beta=.20, explicitly assumed; required sizes are per side in T1_MDA.csv.\n\nLargest thresholds and rare-class shares:\n\n'+table(largest[['dataset','generator','target','tau05','rare_variance_share','n_rare_classes']])+'\n\nRare-class dominance is not asserted from a threshold alone: T1_exceedance_vs_rare.csv reports the actual associations. Normal errors are reported per cell and summarized above; T1_cells_exact.csv permits grouping errors by n_rare_classes.\n'
    mout(summary,dest/'T1_summary.md'); jout({'status':'COMPLETE WITH EXPLICIT EXCLUSIONS','n_attribute':986,'n_memorization':1799,'n_fixed':len(ev),'n_dynamic_excluded':len(df)-len(ev),'elapsed_seconds':time.perf_counter()-t0,'master_seed':MASTER},dest/'T1_STATUS.json'); print(val.to_string(index=False),flush=True)
if __name__=='__main__': main()
