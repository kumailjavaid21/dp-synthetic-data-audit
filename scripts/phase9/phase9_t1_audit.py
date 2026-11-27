# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t1_audit.py --project-root D:\myproject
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
import itertools


def main():
    dest=OUT/'T1_exact_null'; df=readcsv(dest/'T1_cells_exact_v2.csv'); old=readcsv(ROOT/'outputs_v3/phase7/A_characterize/A_cells.csv')
    df['stored_percell_p_source']=''; df['stored_p_comparison_abs_error']=np.nan; matches=0
    for r in old[(old.status=='evaluated')&old.per_cell_p.notna()].itertuples():
        mask=(df.family==r.instrument)&(df.dataset=='uci_dropout')&(df.generator==r.generator)&(df.target==r.target)&(df.seed==r.seed)&(df.epsilon==r.epsilon)&(df.status=='COMPUTED')
        if not mask.any(): continue
        matches+=int(mask.sum()); df.loc[mask,'stored_percell_p']=r.per_cell_p; df.loc[mask,'stored_percell_p_source']=str(ROOT/'outputs_v3/phase7/A_characterize/A_cells.csv'); df.loc[mask,'stored_p_comparison_abs_error']=(df.loc[mask,'p_upper']-r.per_cell_p).abs(); df.loc[mask,'stored_comparison_status']='Stored per-cell p available in Phase7 A_cells; stored per-cell tau remains NOT COMPUTED'
    cout(df,dest/'T1_cells_exact.csv'); ev=df[df.status=='COMPUTED'].copy(); ev['normal_failure_abs_gt_005']=(ev.normal_tau05-ev.tau05).abs()>.005; ev['has_N_lt_10']=ev.n_rare_classes>0
    failure=ev.groupby(['family','has_N_lt_10']).agg(n_cells=('cell_id','size'),n_normal_abs_error_gt_005=('normal_failure_abs_gt_005','sum'),median_normal_abs_error=('normal_tau05',lambda x:float(np.median(np.abs(x-ev.loc[x.index,'tau05']))))).reset_index(); cout(failure,dest/'T1_normal_failure_by_rare.csv')
    # Exhaustive validation of one-sided classes and different present-class counts.
    S=np.array([0,0,0,0,1,1,1,2,2]); correct=np.array([1,0,1,1,0,1,1,1,0],bool); m=np.array([1,1,0,0,1,0,0,1,1],bool); counts=profile(S,correct,m); direct=[]
    sets=[list(itertools.combinations(np.flatnonzero(S==k),int(m[S==k].sum()))) for k in np.unique(S)]
    for parts in itertools.product(*sets):
        mask=np.zeros(len(S),bool); mask[np.concatenate([np.array(x,dtype=int) for x in parts])]=True
        direct.append(np.mean([correct[mask&(S==k)].mean() for k in np.unique(S[mask])])-np.mean([correct[(~mask)&(S==k)].mean() for k in np.unique(S[~mask])]))
    d=distribution(counts); expected=np.asarray(direct); meanerr=abs(expected.mean()-d['mean']); varerr=abs(expected.var()-d['variance']); assert meanerr<1e-12 and varerr<1e-12
    for x in np.unique(expected):
        r=result(d,float(x)); p=float(np.mean(expected>=x-1e-12)); assert r['p_lower']-1e-12<=p<=r['p_upper']+1e-12
    information={'all_checks_passed':True,'n_attribute_fixed':int(ev.family.eq('attribute').sum()),'n_memorization_fixed':int(ev.family.eq('memorization').sum()),'n_dynamic_excluded':int(df.status.ne('COMPUTED').sum()),'n_matching_stored_percell_p':matches,'n_matching_stored_percell_tau':0,'stored_p_max_abs_error':float(df.stored_p_comparison_abs_error.max()),'exhaustive_null_n_allocations':len(expected),'exhaustive_mean_abs_error':meanerr,'exhaustive_variance_abs_error':varerr,'grid_error_is_deterministic_not_MC':True,'authoritative_cells':str(latest(dest/'T1_cells_exact.csv'))}
    jout(information,dest/'T1_AUDIT.json'); text=checked(dest/'T1_summary_v2.md').read_text(encoding='utf-8')
    text=text.replace('Stored T2/T3 NPZs contain predictions/observations, not cell-specific null tau or p;',f'Stored T2/T3 NPZs contain predictions/observations, not cell-specific null tau or p. A later cross-check recovered {matches} matching stored cell-level p-values from Phase7 A_cells.csv (joined in T1_cells_exact_v3.csv); no matching stored cell-level tau was found;')
    text+='\n\nNormal-approximation failures using absolute tau error > .005 (T1_normal_failure_by_rare.csv):\n\n'+table(failure)+'\n\nExhaustive small-sample validation, including one-sided classes: '+json.dumps(information)+'\n'; mout(text,dest/'T1_summary.md'); print(information,flush=True)
if __name__=='__main__': main()
