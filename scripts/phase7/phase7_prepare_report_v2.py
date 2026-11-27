# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_prepare_report_v2.py --project-root D:\myproject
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
from phase7_common import ROOT

def main():
    source=(ROOT/'scripts/v3_revision/phase7_report_v2.py').read_text(encoding='utf-8')
    needle="    supplement.append('The memorization encoding audit and all rare-class postprocessing analyses are reported separately; the primary statistic and its quarantine rules remain unchanged.')"
    replacement="""    neg=cp[(cp.instrument=='attribute')&(cp.generator=='mst')&(cp.target==cfg['negative_control']['target'])].iloc[0]
    if neg.get('status')=='COMPUTED':
        supplement.append(f'The memorization encoding limitation is reported separately, and the preselected {neg.target} check yielded advantage {neg.T_obs:.6f} and p={neg.p_hat:.7f}, so the comparison target is not treated as a guaranteed null.')
    else:
        supplement.append('The memorization encoding limitation is reported separately, and the preselected comparison-target replication was NOT COMPUTED for its recorded reason.')
    cp_display=cp[[c for c in ['instrument','generator','target','n_cells','T_obs','p_hat','MC_SE','new_ci95_low','new_ci95_high','status'] if c in cp]]"""
    if needle not in source: raise RuntimeError('Expected report sentence not found')
    source=source.replace(needle,replacement).replace('{table(cp)}','{table(cp_display)}')
    with (ROOT/'scripts/v3_revision/phase7_report_v3.py').open('x',encoding='utf-8') as f: f.write(source)

if __name__=='__main__': main()
