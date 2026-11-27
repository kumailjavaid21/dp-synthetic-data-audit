# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_mst_results.py --project-root D:\myproject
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
from phase7_instruments import joint_test,bootstrap

def main():
    dest=OUT/'C_replicate/mst_results'; dest.mkdir(exist_ok=True); rows=[]
    for p in sorted((OUT/'C_replicate/checkpoints').glob('mst_*.json')): rows.extend(json.loads(p.read_text())['cells'])
    df=pd.DataFrame(rows)
    if df[['epsilon','seed']].drop_duplicates().shape[0]!=25: raise RuntimeError('MST generation not complete')
    original=json.loads((OUT/'B_reproduce/PRIMARY_ITEMS.json').read_text())['attribute']; results=[]
    for target,g in df.groupby('target'):
        items=g[g.status=='evaluated'].to_dict('records'); rr,null,_,seeds=joint_test(items,B=20000,stream='C_replication'); rr.update(target=target,instrument='attribute',generator='mst',n_seed_clusters=len({r['seed'] for r in items})); ci,_=bootstrap(items,f'C_new_attribute_{target}'); rr.update(ci)
        if target=='Nacionality':
            old,_=bootstrap(original,'C_old_comparison_attribute'); rr['original_advantage']=old['mean']; rr['verdict']='REPLICATES' if rr['p_hat']<=.05 and np.sign(rr['T_obs'])==np.sign(old['mean']) else 'DOES NOT REPLICATE' if rr['p_hat']>.05 else 'NOT COMPUTED'
        results.append(rr); zout(dest/f'null_{target}.npz',draws=null,observed=rr['T_obs']); cout(pd.DataFrame(seeds),dest/f'seeds_{target}.csv')
    cout(pd.DataFrame(results),dest/'C_MST_results.csv'); print(results,flush=True)

if __name__=='__main__': main()
