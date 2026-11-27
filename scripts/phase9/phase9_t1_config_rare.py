# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t1_config_rare.py --project-root D:\myproject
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


def main():
    dest=OUT/'T1_exact_null'; cells=readcsv(latest(dest/'T1_cells_exact.csv')); rows=[]
    for family,source in [('attribute',ROOT/'outputs_v3/phase5/T2_attr_panel/T2_config_exceedance.csv'),('memorization',ROOT/'outputs_v3/phase4/memperm_mem_configs.csv')]:
        old=readcsv(source)
        for r in old.itertuples():
            target=r.sensitive_attr if family=='attribute' else r.attr; g=cells[(cells.family==family)&(cells.dataset==r.dataset)&(cells.generator==r.generator)&(cells.target==target)]; fixed=g[g.status=='COMPUTED']; denominator=float(fixed.null_variance.sum()); share=float((fixed.null_variance*fixed.rare_variance_share).sum()/denominator) if denominator else 0.
            rows.append({'family':family,'dataset':r.dataset,'generator':r.generator,'target':target,'old_global05_exceeds':bool(r.global05 if family=='attribute' else r.exceeds_global05),'old_dataset05_exceeds':bool(r.dataset05 if family=='attribute' else r.exceeds_ds05),'n_all_cells':len(g),'n_fixed_cells':len(fixed),'profile_complete':len(g)==len(fixed),'variance_weighted_rare_share_fixed_cells':share if len(fixed) else np.nan,'rare_dominated_gt_half':share>.5 if len(g)==len(fixed) else 'NOT COMPUTED: incomplete fixed-denominator profile','historical_flag_source':str(source),'note':'Descriptive weighted share across cell variances, not the variance of a cross-seed configuration mean'})
    result=pd.DataFrame(rows); cout(result,dest/'T1_config_rare_dominance.csv'); ev=result[result.profile_complete]; cross=ev.groupby(['family','old_global05_exceeds','rare_dominated_gt_half']).size().reset_index(name='n_configurations'); cout(cross,dest/'T1_rare_dominance_contingency.csv'); print(cross.to_string(index=False),flush=True)
    text=checked(latest(dest/'T1_summary.md')).read_text(encoding='utf-8'); text+='\n\nHistorical configuration exceedances versus rare-variance dominance (>50%), using complete fixed-denominator profiles only:\n\n'+table(cross)+'\n\nSources: T1_config_rare_dominance.csv links every configuration to its original pooled-threshold flags and T1 cell variance shares. This is an association check, not a new configuration p-value or replacement of the original pooled thresholds. The full table retains incomplete profiles explicitly rather than classifying them as non-rare.\n'; mout(text,dest/'T1_summary.md')
if __name__=='__main__': main()
