# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_final_check.py --project-root D:\myproject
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
import ast
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from phase5_common import ROOT,OUT,jsonout
from phase5_report import latest

def main():
    parsed=[]
    for p in (ROOT/'scripts/v3_revision').glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8-sig'),str(p)); parsed.append(str(p))
    c=pd.read_csv(OUT/'T2_attr_panel/T2_attr_panel_reproduced.csv'); ev=c[c.quarantine_status=='evaluated']
    if len(c)!=1800 or len(ev)!=986 or ev.abs_difference.max()>1e-6: raise RuntimeError('T2 validation failed')
    mem=pd.read_csv(latest(OUT/'T3_multiplicity/T3_config_pvalues_memorization.csv')); attr=pd.read_csv(latest(OUT/'T3_multiplicity/T3_config_pvalues_attribute.csv'))
    if len(mem)!=82 or len(attr)!=49 or int(mem.n_cells.sum())!=1799 or int(attr.n_cells.sum())!=986: raise RuntimeError('T3 denominators failed')
    both=pd.concat([mem,attr],ignore_index=True); sy=false_discovery_control(both.p_raw,method='by'); byerr=float(np.max(np.abs(sy-both.p_BY_combined)))
    if byerr>1e-12: raise RuntimeError('Combined BY mismatch')
    t4=pd.read_csv(latest(OUT/'T4_unsafe_v2/T4_per_release.csv')); group=pd.read_csv(latest(OUT/'T4_unsafe_v2/T4_groups.csv')); m1=group[group['mode']=='M1']; ctl=group[group['mode']=='control']
    if len(t4)!=63 or len(group)!=21: raise RuntimeError('T4 denominators failed')
    if m1[['A1_domain_private','A2_budget_misaccounted','A3_no_meaningful_dp']].any().any(): raise RuntimeError('Unexpected M1 assertion')
    forbidden=[str(p) for d in [OUT,ROOT/'scripts/v3_revision'] for p in d.rglob('*') if p.suffix.lower() in {'.tex','.bib','.cls','.pdf'}]
    if forbidden: raise RuntimeError('Forbidden-format artifact')
    jsonout({'all_checks_passed':True,'new_entrypoint_scripts_parsed':len(parsed),'T2_planned':len(c),'T2_evaluated':len(ev),'T3_mem_configs':len(mem),'T3_attr_configs':len(attr),'T3_combined_BY_vs_scipy_max_error':byerr,'T4_releases':len(t4),'T4_groups':len(group),'T4_M1_assertions_fired':int(m1[['A1_domain_private','A2_budget_misaccounted','A3_no_meaningful_dp']].to_numpy().sum()),'T4_control_group_flags':int(ctl.any_instrument.sum()),'prohibited_extension_new_files':forbidden},OUT/'FINAL_CHECKS.json')

if __name__=='__main__': main()
