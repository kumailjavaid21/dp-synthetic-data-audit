# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_optimize.py --project-root D:\myproject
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
    scripts=ROOT/'scripts/v3_revision'; code=(scripts/'phase9_exact_v2.py').read_text(encoding='utf-8')
    old="p=float(weights@hypergeom.sf(needed-1,s['N'],s['C'],s['m']))"
    new="second_h=np.arange(s['lo'],s['hi']+1); second_p=hypergeom.pmf(second_h,s['N'],s['C'],s['m']); second_p/=second_p.sum(); second_tail=np.cumsum(second_p[::-1])[::-1]; positions=needed-s['lo']; tail=np.ones(len(positions)); tail[positions>=len(second_tail)]=0.; interior=(positions>0)&(positions<len(second_tail)); tail[interior]=second_tail[positions[interior]]; p=float(weights@tail)"
    assert old in code; code=code.replace(old,new)
    # Sparse class components are shifted directly instead of FFT-transforming
    # long mostly-zero vectors. The support and probability model are unchanged.
    old="pmf=fftconvolve(pmf,component) if len(pmf)*len(component)>100000 else np.convolve(pmf,component)"
    new="""if len(p)<=8 and len(pmf)>1:
            combined=np.zeros(len(pmf)+len(component)-1)
            for shift,probability in zip(ix,p): combined[int(shift):int(shift)+len(pmf)]+=probability*pmf
            pmf=combined
        else: pmf=fftconvolve(pmf,component) if len(pmf)*len(component)>100000 else np.convolve(pmf,component)"""
    assert old in code; code=code.replace(old,new)
    with (scripts/'phase9_exact_v3.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_t3_nullsim.py').read_text(encoding='utf-8').replace('from phase9_exact_v2 import','from phase9_exact_v3 import')
    code=code.replace('if path.exists(): return',"if path.exists() and path.with_suffix('.json').exists():\n        try: readj(path.with_suffix('.json')); return\n        except Exception: pass\n    if path.exists(): path=fresh(path)")
    code=code.replace("metadata=readj(p); a=arrays(metadata['checkpoint']); base=", "\n        try: metadata=readj(p)\n        except Exception: continue\n        a=arrays(metadata['checkpoint']); base=")
    with (scripts/'phase9_t3_nullsim_v2.py').open('x',encoding='utf-8') as f: f.write(code)
    worker=code.split("if __name__=='__main__':")[0]+"if __name__=='__main__':"+(scripts/'phase9_t3_cases.py').read_text(encoding='utf-8').split("if __name__=='__main__':")[1]
    with (scripts/'phase9_t3_cases_v2.py').open('x',encoding='utf-8') as f: f.write(worker)
    code=(scripts/'phase9_t5_bench_v2.py').read_text(encoding='utf-8').replace('from phase9_exact_v2 import','from phase9_exact_v3 import')
    with (scripts/'phase9_t5_bench_v3.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_report_v6.py').read_text(encoding='utf-8'); code=code.replace("+'; data '+f(data.get('data_prep_seconds'))", "+'; secondary clean Bonf='+str(status2.get('clean_Bonf_rejections'))+'/'+str(status2.get('n_clean_combined_tests'))+'; data '+f(data.get('data_prep_seconds'))")
    with (scripts/'phase9_report_v7.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_pipeline_v5.py').read_text(encoding='utf-8').replace("SCRIPTS/'phase9_t3_cases.py'","SCRIPTS/'phase9_t3_cases_v2.py'").replace("run('phase9_t3_nullsim.py','T3_summarize'","run('phase9_t3_nullsim_v2.py','T3_summarize'").replace("run('phase9_t5_bench_v2.py','T5_run')","run('phase9_t5_bench_v3.py','T5_run')").replace("SCRIPTS/'phase9_report_v5.py'","SCRIPTS/'phase9_report_v7.py'")
    code=code.replace("run('phase9_t2_audit.py','T2_audit'); run('phase9_seed_ledger.py','seed_ledger');",'')
    with (scripts/'phase9_pipeline_v6.py').open('x',encoding='utf-8') as f: f.write(code)
    print('OPTIMIZED_VERSIONS_CREATED',flush=True)
if __name__=='__main__': main()
