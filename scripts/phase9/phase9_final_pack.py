# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_final_pack.py --project-root D:\myproject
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
    scripts=ROOT/'scripts/v3_revision'; code=(scripts/'phase9_t4_joint_v2.py').read_text(encoding='utf-8')
    code=code.replace('for b in range(B):\n                rs=int(rng.integers(0,2**32-1))', "recorded_draw_seeds=np.empty(B,dtype=np.uint32)\n            for b in range(B):\n                rs=seed('T4_pool_draw',ds,b); recorded_draw_seeds[b]=rs")
    code=code.replace('perm=rng.permutation(indexes);','perm=np.random.default_rng(rs).permutation(indexes);')
    code=code.replace('draws=draws,B=B,derived_seed=derived)','draws=draws,B=B,derived_seed=derived,draw_seeds=recorded_draw_seeds)')
    with (scripts/'phase9_t4_joint_v3.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_report_v2.py').read_text(encoding='utf-8')
    code=code.replace('Only the three explicitly authorized new MST seeds were trained;', 'Seed lineage is recorded in T2_bigdata/SEED_LEDGER.csv and SEED_NOTES.md: the prescribed seeds and legacy spike seed=s+9 are retained explicitly, while newly derived streams use the master SHA rule. T4 records every pool-draw sub-seed. Only the three explicitly authorized new MST seeds were trained;')
    code=code.replace('The inverse-square-root statement follows', 'Raw threshold scaling can also reflect nonzero null means from unequal class support; only centered noise scales universally under the stated fixed-profile assumptions. Nonpositive tau values are omitted from log fits. The inverse-square-root statement follows')
    code=code.replace('Spike construction preserves release size', 'Epsilon=1 refers to the clean MST fit; spiked variants are deliberate leakage controls. Spike construction preserves release size')
    with (scripts/'phase9_report_v3.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_pipeline_v2.py').read_text(encoding='utf-8').replace("run('phase9_t2_audit.py','T2_audit');", "run('phase9_t2_audit.py','T2_audit'); run('phase9_seed_ledger.py','seed_ledger');")
    code=code.replace("run('phase9_t4_joint_v2.py','T4_run')","run('phase9_t4_joint_v3.py','T4_run')").replace("SCRIPTS/'phase9_report_v2.py'","SCRIPTS/'phase9_report_v3.py'")
    with (scripts/'phase9_pipeline_v3.py').open('x',encoding='utf-8') as f: f.write(code)
    print('FINAL_PACK_CREATED',flush=True)
if __name__=='__main__': main()
