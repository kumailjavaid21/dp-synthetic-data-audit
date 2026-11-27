# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_syntax_only.py --project-root D:\myproject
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
import ast
paths=[p for p in (ROOT/'scripts/v3_revision').glob('phase9_*.py') if p.name!='phase9_pipeline_v6.py']
for p in paths: ast.parse(p.read_text(encoding='utf-8'),str(p))
print('AUTHORITATIVE_AND_VALID_INTERMEDIATE_SOURCES_PARSED',len(paths),'known_superseded_syntax_artifact_excluded',flush=True)
