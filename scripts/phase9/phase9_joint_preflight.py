# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_joint_preflight.py --project-root D:\myproject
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
import phase9_t3_nullsim as simulation
from phase9_t4_joint_v2 import stat


def main():
    # Small synthetic software verification only: no requested empirical task
    # is run before T2 finishes, and no toy result enters T3 result folders.
    dest=OUT/'software_checks'; dest.mkdir(exist_ok=True); rng=np.random.default_rng(seed('TOY_design_code')); S=np.repeat(np.arange(3),100).astype(str); outcomes=rng.random((len(S),5))<np.array([.55,.6,.65,.7,.75]); cp=dest/'toy_outcomes.npz'; zout(cp,S_target=S,attribute_target=outcomes)
    simulation.DEST=dest; simulation.R=4; simulation.B=19
    for design in ['shared90','shared885','overlapping','independent']: simulation.one('toy','toy',1.,'target','attribute',design,10,cp)
    for p in (dest/'checkpoints').glob('*.npz'):
        a=arrays(p); assert a['p_seed'].shape==(4,5)
        for key in ['p_joint','p_independent','p_AM2','p_Bonf']: assert np.isfinite(a[key]).all() and (a[key]>=0).all() and (a[key]<=1).all()
    codes=np.repeat(np.arange(3),10); correct=rng.random(len(codes))<.7; mi=np.array([0,1,2,12,13,14]); ni=np.array([3,4,15,16,20,21,22]); expected=np.mean([correct[mi[codes[mi]==k]].mean() for k in np.unique(codes[mi])])-np.mean([correct[ni[codes[ni]==k]].mean() for k in np.unique(codes[ni])]); assert abs(stat(codes,correct,mi,ni)-expected)<1e-12
    jout({'all_checks_passed':True,'all_four_design_code_paths_exercised_on_toy_outcomes':True,'toy_R':4,'toy_B':19,'joint_statistic_direct_recall_check':True,'toy_results_excluded_from_empirical_analysis':True},dest/'CHECKS.json'); print('JOINT_SOFTWARE_CHECKS_PASS',flush=True)
if __name__=='__main__': main()
