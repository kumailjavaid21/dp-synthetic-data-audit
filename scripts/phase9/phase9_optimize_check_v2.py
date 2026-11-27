# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_optimize_check_v2.py --project-root D:\myproject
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
import phase9_exact_v2 as old
import phase9_exact_v3 as new
import ast


def main():
    rng=np.random.default_rng(seed('OPTIMIZATION_VERIFICATION')); max_error=0.; t_old=0.; t_new=0.
    for rep in range(40):
        N=rng.integers(20,1800,size=2); C=np.array([rng.integers(1,int(n)) for n in N]); m=N//2; counts=np.column_stack([N,C,m]); H=np.array([rng.hypergeometric(int(c),int(n-c),int(mm)) for n,c,mm in counts]); rows=old.parameters(counts); observed=sum(float(r['a'])*h+float(r['b']) for r,h in zip(rows,H)); d={'counts':counts,'pmf':np.array([1.]),'x0':0.,'step':1.,'error':0.,'mode':'verification'}
        t=time.perf_counter(); before=old.result(d,observed); t_old+=time.perf_counter()-t; t=time.perf_counter(); after=new.result(d,observed); t_new+=time.perf_counter()-t; max_error=max(max_error,abs(before['p_upper']-after['p_upper']))
    assert max_error<1e-11,max_error
    counts=np.array([[10,4,5],[8,3,4],[20,8,10]]); d1=old.distribution(counts); d2=new.distribution(counts); assert d1['step']==d2['step'] and d1['error']==d2['error']; assert np.max(np.abs(d1['pmf']-d2['pmf']))<1e-12
    for p in [p for p in (ROOT/'scripts/v3_revision').glob('phase9_*.py') if p.name!='phase9_pipeline_v6.py']: ast.parse(p.read_text(encoding='utf-8'),str(p))
    jout({'all_checks_passed':True,'n_two_active_class_profiles':40,'max_abs_tail_difference':max_error,'old_tail_seconds':t_old,'new_tail_seconds':t_new,'sparse_vs_fft_pmf_max_abs_error':float(np.max(np.abs(d1['pmf']-d2['pmf']))),'statistical_support_and_error_bound_unchanged':True},OUT/'OPTIMIZATION_CHECK.json'); print('OPTIMIZATION_CHECK_PASS',max_error,t_old,t_new,flush=True)
if __name__=='__main__': main()
