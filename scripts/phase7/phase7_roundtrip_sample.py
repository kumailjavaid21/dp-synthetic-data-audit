# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_roundtrip_sample.py --project-root D:\myproject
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
import json
from phase7_common import *
from phase7_instruments import score
from phase7_c import fresh_split

def main():
    rows=[]
    for p in sorted((OUT/'C_replicate/checkpoints').glob('*.json')): rows.extend(json.loads(p.read_text())['cells'])
    df=pd.DataFrame(rows); selected=df[df.status=='evaluated'].groupby(['instrument','generator','target'],sort=True).head(1); checks=[]
    for r in selected.itertuples():
        _,_,_,m,n,*_=fresh_split(int(r.seed)); a=score(pd.read_csv(r.synth_path),m,n,r.target,r.instrument,int(r.seed))
        with np.load(r.cache_path,allow_pickle=False) as z: cached={k:z[k] for k in ['S','P','observed']}
        checks.append({'cell_id':r.cell_id,'status_match':a['status']==r.status,'labels_exact':bool(np.array_equal(cached['S'],a['S'])),'predictions_exact':bool(np.array_equal(cached['P'],a['P'])),'advantage_error':abs(float(cached['observed'])-a['observed'])})
    cout(pd.DataFrame(checks),OUT/'C_replicate/C_early_csv_roundtrip_check.csv'); print(checks,flush=True)
    if not all(r['status_match'] and r['labels_exact'] and r['predictions_exact'] and r['advantage_error']<1e-9 for r in checks): raise RuntimeError('Early saved-release scoring mismatch')

if __name__=='__main__': main()
