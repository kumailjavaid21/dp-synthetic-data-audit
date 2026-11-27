# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_probe.py --project-root D:\myproject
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
    rows=[]
    for sub in ['phase4','phase5','phase7']:
        for p in (ROOT/'outputs_v3'/sub).rglob('*.csv'):
            if 'checkpoint' in str(p): continue
            rows.append({'path':str(p),'columns':','.join(readcsv(p,nrows=0).columns)})
    cout(pd.DataFrame(rows),OUT/'INPUT_TABLE_SCHEMA.csv')
    for r in rows:
        if any(x in r['columns'] for x in ['tau','p_hat','p_perm']): print(r,flush=True)
    from folktables import ACSEmployment
    print('FOLKTABLES',ACSEmployment.features,flush=True)
    raw=readcsv(ROOT/'data/raw/acs_pums_cache/2018/1-Year/psam_p06.csv',usecols=['AGEP']); print('LOCAL_RAW_N',len(raw),flush=True)
    print('DONE',flush=True)
if __name__=='__main__': main()
