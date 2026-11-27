# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_c_semantic_check.py --project-root D:\myproject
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
import argparse
from phase7_common import *
from phase7_instruments import joint_test

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--plan-only',action='store_true'); args=ap.parse_args(); dest=OUT/'C_replicate'
    if args.plan_only:
        jout({'role':'Descriptive encoding diagnostic only; does not replace the primary replication statistic or its verdict','configuration':'uci_dropout/dp_aim/Nacionality memorization','action':'Align true and predicted target codes to their actual Nacionality values, retaining exactly the primary evaluated release cohort and the same raw-sensitive-value joint permutations','run_regardless_of_primary_result':True,'B':20000,'master_seed':MASTER,'generator_changes':'none','reason':'The original-data target audit found that independently sorted member/nonmember/synthetic codes can denote different actual categories'},dest/'C_semantic_diagnostic_plan.json'); return
    cells=pd.read_csv(latest(dest/'C_new_seed_cells.csv')); g=cells[(cells.generator=='dp_aim')&(cells.instrument=='memorization')&(cells.target=='Nacionality')&(cells.status=='evaluated')]
    if not len(g): jout({'status':'NOT COMPUTED','reason':'No evaluated new AIM releases'},dest/'C_semantic_diagnostic.json'); return
    rr,null,_,sd=joint_test(g.to_dict('records'),B=20000,variant_name='semantic_primary',stream='C_replication'); rr.update(role='Descriptive semantic-alignment sensitivity; not a replacement primary or multiplicity-corrected replication claim',instrument='memorization',generator='dp_aim',target='Nacionality'); cout(pd.DataFrame([rr]),dest/'C_semantic_diagnostic.csv'); cout(pd.DataFrame(sd),dest/'C_semantic_seeds.csv'); zout(dest/'C_semantic_null.npz',draws=null,observed=rr['T_obs']); print(rr,flush=True)

if __name__=='__main__': main()
