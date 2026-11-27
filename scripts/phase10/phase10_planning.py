# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_planning.py --project-root D:\myproject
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
from scipy.stats import norm


def main():
    source=OLD/'T1_exact_null/T1_MDA_v2.csv'; cells_source=OLD/'T1_exact_null/T1_cells_exact_v3.csv'; mda=readcsv(source); cells=readcsv(cells_source); rows=[]
    for (dataset,target),g in mda.groupby(['dataset','target'],sort=True):
        coefficients=g.median_n_times_variance.unique(); assert len(coefficients)==1; c=float(coefficients[0]); panel=cells[(cells.dataset==dataset)&(cells.target==target)]; fixed=panel[panel.status=='COMPUTED']; ns=fixed.n_eval_per_side.unique(); assert len(ns)==1; n=int(ns[0]); reconstructed=float(np.median(fixed.n_eval_per_side*fixed.null_variance)); assert abs(c-reconstructed)<1e-10
        alpha=float(g.alpha.iloc[0]); beta=float(g.beta.iloc[0]); assert alpha==.05 and beta==.2; z=norm.ppf(1-alpha)+norm.ppf(1-beta); total=float(fixed.null_variance.sum()); share=float((fixed.null_variance*fixed.rare_variance_share).sum()/total) if total>0 else np.nan; maxshare=float(fixed.rare_variance_share.max()); flag='R' if share>.5 else ('MIXED' if maxshare>.5 else '-')
        row={'dataset':dataset,'target':target,'n_actual_per_side':n,'alpha':alpha,'beta':beta,'median_n_times_variance':c,'MDA_at_actual_n':float(z*math.sqrt(c/n)),'rare_flag':flag,'variance_weighted_rare_share':share,'max_cell_rare_share':maxshare,'n_all_cells':len(panel),'n_fixed_cells':len(fixed),'n_nonzero_variance_cells':int((fixed.null_variance>0).sum()),'planning_status':'DEGENERATE: source median variance is zero; formal zeros are not a zero-sample recommendation' if c==0 else 'PROFILE-BASED APPROXIMATION','MDA_source':str(source),'actual_n_and_rare_source':str(cells_source),'assumption':g.assumption.iloc[0]}
        for delta,name in [(.01,'0p01'),(.005,'0p005'),(.0025,'0p0025')]:
            r=g[np.isclose(g.target_MDA,delta)].iloc[0]; expected=math.ceil(z*z*c/delta**2); assert expected==int(r.required_n_per_side); row['n_for_'+name+'_source']=int(r.required_n_per_side); row['n_for_'+name+'_interpretable']=int(r.required_n_per_side) if c>0 else np.nan
        rows.append(row)
    result=pd.DataFrame(rows); path=cout(result,OUT/'P10_planning.csv'); mout('Source columns used from `T1_MDA_v2.csv`: `dataset`, `target`, `alpha`, `beta`, `target_MDA`, `median_n_times_variance`, `required_n_per_side`, `assumption`. Actual evaluation size comes from `T1_cells_exact_v3.csv:n_eval_per_side` among status=COMPUTED rows; variance diagnostics use `null_variance` and `rare_variance_share` from the same rows. MDA(n)=(z_(1-alpha)+z_(1-beta))*sqrt(median_n_times_variance/n). The median coefficient is reproduced from the fixed-cell panel before calculation.\n\n`R` means more than half the sum of fixed-cell variances is attributed to classes with pooled N_k<10; `MIXED` means some cells have rare-share>50% but the weighted aggregate does not; `-` means no such dominating cell. This is a descriptive aggregate across the same evaluated profiles, not a cross-seed joint variance. The supplied source coefficient pools instruments/generators and cannot specify every individual release. Nacionality has source median coefficient=0: formal source MDA/required-n zeros are preserved and flagged DEGENERATE, with interpretable sample-size recommendations left unavailable.\n\n'+table(result)+'\n\nSource output: '+str(path)+'\n',OUT/'P10_planning_notes.md'); print(result[['dataset','target','n_actual_per_side','MDA_at_actual_n','n_for_0p01_source','n_for_0p005_source','n_for_0p0025_source','rare_flag']].to_string(index=False),flush=True)
if __name__=='__main__': main()
