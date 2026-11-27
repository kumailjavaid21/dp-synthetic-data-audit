# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_prepare_report_v3.py --project-root D:\myproject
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
    source=(ROOT/'scripts/v3_revision/phase7_report_v3.py').read_text(encoding='utf-8')
    line="    cp_display=cp[[c for c in ['instrument','generator','target','n_cells','T_obs','p_hat','MC_SE','new_ci95_low','new_ci95_high','status'] if c in cp]]\n"
    source=source.replace('    # New partitions are checked',line+'    # New partitions are checked')
    for sub,var in [('A_summary.md','A'),('B_summary.md','B'),('C_summary.md','D')]:
        source=source.replace(f"src({var}/'{sub}')",f"src(latest({var}/'{sub}'))")
    with (ROOT/'scripts/v3_revision/phase7_report_v4.py').open('x',encoding='utf-8') as f: f.write(source)

if __name__=='__main__': main()
