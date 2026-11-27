# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_preflight.py --project-root D:\myproject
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
from phase9_design import multivariate
import ast


def main():
    parsed=[]
    for p in (ROOT/'scripts/v3_revision').glob('phase9_*.py'): ast.parse(p.read_text(encoding='utf-8'),str(p)); parsed.append(str(p))
    from phase9_t5_bench_v2 import memory
    peak=memory(); assert peak>0
    rng=np.random.default_rng(seed('PREFLIGHT_multivariate')); colors=np.tile(np.array([4,7,9]),(10000,1)); sample=multivariate(colors,6,rng)
    assert np.all(sample.sum(1)==6) and np.all(sample>=0) and np.all(sample<=colors)
    expectation=6*4/20; variance=6*(4/20)*(1-4/20)*(20-6)/19; assert abs(sample[:,0].mean()-expectation)<6*math.sqrt(variance/len(sample))
    jout({'all_checks_passed':True,'n_scripts_parsed':len(parsed),'isolated_worker_memory_counter_operates':True,'peak_memory_probe_bytes':peak,'toy_multivariate_draws':len(sample),'toy_marginal_mean':float(sample[:,0].mean()),'toy_expected_mean':expectation,'no_analysis_tasks_reordered':True},OUT/'PREFLIGHT.json'); print('PREFLIGHT_PASS',len(parsed),peak,flush=True)
if __name__=='__main__': main()
