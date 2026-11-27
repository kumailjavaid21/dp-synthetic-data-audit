# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_defs.py --project-root D:\myproject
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
from pathlib import Path
from phase5_common import ROOT

COPIES=ROOT/'scripts/v3_revision/from_phase4_session'

def load_defs(name,marker):
    path=COPIES/name
    src=path.read_text(encoding='utf-8-sig').split(marker)[0]
    tree=ast.parse(src,str(path))
    tree.body=[n for n in tree.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='mkdir')]
    env={'__file__':str(path),'__name__':'phase5_imported_definitions'}
    exec(compile(tree,str(path),'exec'),env)
    return env
