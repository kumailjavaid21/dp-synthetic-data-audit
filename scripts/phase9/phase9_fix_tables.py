# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_fix_tables.py --project-root D:\myproject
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
    scripts=ROOT/'scripts/v3_revision'; code=(scripts/'phase9_t2_manage.py').read_text(encoding='utf-8').replace('from phase9_common import *','from phase9_common import *\nfrom phase9_table import table')
    code=code.replace("time.time()-(DEST/'data.log').stat().st_ctime", "max((DEST/f'seed{s}/DONE.json').stat().st_ctime for s in [101,202,303])-(DEST/'data.log').stat().st_ctime")
    with (scripts/'phase9_t2_manage_v2.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_report_v5.py').read_text(encoding='utf-8').replace('from phase9_common import *','from phase9_common import *\nfrom phase9_table import table')
    with (scripts/'phase9_report_v6.py').open('x',encoding='utf-8') as f: f.write(code)
    print('REPORT_TABLE_FIX_READY',flush=True)
if __name__=='__main__': main()
