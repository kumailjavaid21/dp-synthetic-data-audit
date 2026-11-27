# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_inventory_t1.py --project-root D:\myproject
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
import csv
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from phase5_common import ROOT,OUT,MASTER,csvout,jsonout,mdout

def main():
    dest=OUT/'T1_denominators'
    inv=[]
    with (OUT/'MANIFEST_before.csv').open(encoding='utf-8',newline='') as f: paths=[r['path'] for r in csv.DictReader(f)]
    for p in paths:
        if '\\outputs_v3\\' in p and p.endswith('.csv'):
            df=pd.read_csv(p); adv=[c for c in df if 'adv' in c.lower()]; keys=[c for c in ['dataset','generator','epsilon','seed','sensitive_attr','attr','spec','variant','instrument'] if c in df]
            inv.append({'path':p,'n_rows':len(df),'columns':' | '.join(df.columns),'advantage_columns':' | '.join(adv),'candidate_cell_keys':' | '.join(keys)})
    csvout(pd.DataFrame(inv),OUT/'INVENTORY_panels.csv')
    c=pd.read_csv(ROOT/'outputs_v3/phase2c/C_grid_cells.csv'); a=pd.read_csv(ROOT/'outputs_v3/phase2/A_full_measured_panel.csv')
    names={col:sorted(c[col].unique().tolist()) for col in ['dataset','generator','epsilon','seed']}
    folders={d.name:sorted(g.name for g in d.iterdir() if g.is_dir()) for d in (ROOT/'outputs_v2/grid').iterdir() if d.is_dir()}
    mdout('# Phase 5 inventory\n\nMaster seed: '+str(MASTER)+'\n\n'+str(names)+'\n\nAll observed grid generator folders (PRE_REBIN archives excluded from primary panel):\n\n'+str(folders)+'\n\nExact panel rows, column names, advantage fields and identifier candidates are in `'+str(OUT/'INVENTORY_panels.csv')+'`. Primary cell identifiers: dataset, generator, epsilon, seed, sensitive_attr. Primary attribute advantage: qi_advantage. Memorization advantage: aia_advantage. These instruments must not be conflated.\n\n'+pd.DataFrame(inv).to_string(index=False),OUT/'INVENTORY.md')
    cl=c.copy(); cl['bucket']=np.where(c.status=='missing_synth','skipped_release',np.where(c.status=='degenerate_synth_labels','degenerate_synth_label',np.where(c.is_degenerate.fillna(False).astype(bool),'constant_predictor','evaluated')))
    csvout(cl,dest/'T1a_attr_cells_classified.csv'); csvout(cl.groupby(['bucket','dataset','generator']).size().rename('n').reset_index(),dest/'T1a_counts.csv')
    evalc=cl[cl.bucket=='evaluated']; aclean=a[~a.is_degenerate.astype(bool)]
    csvout(a[a.is_degenerate.astype(bool)],dest/'T1b_quarantined_cells.csv')
    csvout(a.groupby(['dataset','generator','cell_class']).size().rename('n').reset_index(),dest/'T1b_counts.csv')
    broken=pd.read_csv(ROOT/'outputs_v3/phase4/broken_instruments.csv'); assertion=pd.read_csv(ROOT/'outputs_v3/phase4/broken_assertions.csv'); contrast=pd.read_csv(ROOT/'outputs_v3/phase4/broken_contrast.csv')
    broken['cohort']=np.where(broken.variant.str.startswith('control'),'control','unsafe')
    br=[]
    for cohort,g in broken.groupby('cohort'):
        for inst in ['mem','attr']:
            count=int((g[f'{inst}_adv']>g[f'{inst}_tau05']).sum())
            br.append({'cohort':cohort,'instrument':inst,'n_releases':len(g),'n_groups':g.groupby(['dataset','variant']).ngroups,'n_exceed':count,'expected_005':len(g)*.05,'one_sided_binomial_p':binomtest(count,len(g),.05,alternative='greater').pvalue})
    csvout(pd.DataFrame(br),dest/'T1c_exceedances.csv')
    csvout(broken.merge(assertion,on=['dataset','variant','seed']),dest/'T1c_release_details.csv'); csvout(contrast,dest/'T1c_original_group_decisions.csv')
    info={'master_seed':MASTER,'randomness':'none; counts from frozen panels','T1a_buckets':cl.bucket.value_counts().to_dict(),'T1a_configs':evalc.groupby(['dataset','generator','sensitive_attr']).ngroups,'T1b_measured':len(a),'T1b_quarantined':int(a.is_degenerate.sum()),'T1b_evaluated':len(aclean),'T1b_configs':aclean.groupby(['dataset','generator','sensitive_attr']).ngroups,'T1b_reasons':a[a.is_degenerate.astype(bool)].cell_class.value_counts().to_dict(),'T1c':br,'group_aggregation':'broken_eval.py uses max over seeds of per-release exceedance, not a calibrated group mean/permutation test'}
    jsonout(info,dest/'T1_summary.json'); print(info,flush=True)

if __name__=='__main__': main()
