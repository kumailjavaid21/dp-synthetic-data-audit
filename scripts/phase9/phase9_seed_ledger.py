# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_seed_ledger.py --project-root D:\myproject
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
    for s in [101,202,303]:
        for name,value,rule in [('pool_split',s,'prescribed seed'),('training_member_subsample',s,'preserved pandas sample convention'),('MST_fit',s,'prescribed seed; both Python/numpy global and fit seed'),('nested_evaluation_order',seed('T2_eval',s),'SHA256(20261127|T2_eval|seed), uint32 little endian'),('spike_base',s,'preserved phase2d_frac.py construction seed'),('spike_member',s+9,'preserved phase2d_frac.py seed+9 construction')]: rows.append({'task':'T2','primary_seed':s,'stream':name,'actual_seed':value,'rule':rule})
    rows.append({'task':'T2_data','primary_seed':42,'stream':'golden_reproduction','actual_seed':42,'rule':'fixed historical subsample/split seed; validation only'})
    cout(pd.DataFrame(rows),OUT/'T2_bigdata/SEED_LEDGER.csv'); mout('Master seed is 20261127. Newly derived simulation, permutation, evaluation and benchmark streams use SHA256 as specified. User-prescribed release/split seeds and source-prescribed legacy scoring/spike seeds are preserved explicitly: T2 pandas base seed=s and exact-copy seed=s+9 follow phase2d_frac.py, and the old-data golden reproduction uses its historical seed42. Every actual T2 seed is in SEED_LEDGER.csv; these inherited formulas are not described as SHA-derived. T3 immutable metadata and T4 draw-seed arrays record their respective derived streams.\n',OUT/'SEED_NOTES.md'); print('SEED_LEDGER',len(rows),flush=True)
if __name__=='__main__': main()
