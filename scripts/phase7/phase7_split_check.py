# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_split_check.py --project-root D:\myproject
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
import json
from phase7_common import *

def main():
    cfg=json.loads((OUT/'C_replicate/C_plan.json').read_text()); pool_n=cfg['n_pool']; rows=[]; original_test=set(range(3539,pool_n))
    for s in cfg['new_split_seeds']:
        p=OUT/'C_replicate/splits'/f'seed{s}.npz'
        with np.load(p,allow_pickle=False) as a: tr=set(a['member_pool_record_ids'].tolist()); te=set(a['nonmember_pool_record_ids'].tolist()); em=set(a['evaluation_member_ids'].tolist()); en=set(a['evaluation_nonmember_ids'].tolist())
        okay=not(tr&te) and tr|te==set(range(pool_n)) and em.issubset(tr) and en.issubset(te)
        rows.append({'seed':s,'n_train':len(tr),'n_test':len(te),'n_eval_members':len(em),'n_eval_nonmembers':len(en),'membership_changes_from_original':len(te.symmetric_difference(original_test)),'valid_disjoint_partition':okay,'fresh_membership':te!=original_test})
    cout(pd.DataFrame(rows),OUT/'C_replicate/C_split_precheck.csv')
    for p in (ROOT/'scripts/v3_revision').glob('phase7_*.py'): ast.parse(p.read_text(encoding='utf-8'),str(p))
    if not all(r['valid_disjoint_partition'] and r['fresh_membership'] for r in rows): raise RuntimeError('New split validity failed')
    print(rows)

if __name__=='__main__': main()
