# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_figure_env_v2.py --project-root D:\myproject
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
import os,runpy
os.environ['MPLCONFIGDIR']=str(OUT/'figures/mplconfig')
(OUT/'figures/mplconfig').mkdir(exist_ok=True)
runpy.run_path(str(ROOT/'scripts/v3_revision/phase9_figures_v2.py'),run_name='__main__')
