# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t1_refine.py --project-root D:\myproject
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
    original=ROOT/'scripts/v3_revision/phase9_exact.py'; code=original.read_text(encoding='utf-8')
    code=code.replace("return {'pmf':pmf", "return {'counts':np.asarray(counts,int),'pmf':pmf")
    start=code.index('def result(d,observed):'); end=code.index('\ndef hyper_mc',start)
    code=code[:start]+'''def result(d,observed):
    pmf=d['pmf']; cdf=np.cumsum(pmf)
    def tau(q): return d['x0']+min(len(pmf)-1,int(np.searchsorted(cdf,q)))*d['step']
    def tail(x):
        j=int(np.ceil((x-d['x0']-1e-12)/d['step']))
        return float(pmf[max(j,0):].sum()) if j<len(pmf) else 0.
    p=tail(observed); pl=tail(observed+d['error']); pu=tail(observed-d['error']); method=d['mode']
    rows=parameters(d['counts']); active=[r for r in rows if r['hi']>r['lo']]
    constant=sum(float(r['b']) for r in rows)+sum(float(r['a'])*r['lo'] for r in rows if r['hi']==r['lo'])
    if len(active)<=2:
        if not active: p=float(constant>=observed-1e-12)
        elif len(active)==1:
            r=active[0]; needed=math.ceil((observed-constant-1e-12)/float(r['a'])); p=float(hypergeom.sf(needed-1,r['N'],r['C'],r['m']))
        else:
            r,s=active; h=np.arange(r['lo'],r['hi']+1); weights=hypergeom.pmf(h,r['N'],r['C'],r['m']); weights/=weights.sum()
            needed=np.ceil((observed-constant-float(r['a'])*h-1e-12)/float(s['a'])).astype(np.int64)
            p=float(weights@hypergeom.sf(needed-1,s['N'],s['C'],s['m']))
        p=min(1.,max(0.,p)); pl=pu=p; method='unrounded exact hypergeometric tail convolution'
    return {'tau05':tau(.95),'tau01':tau(.99),'tau05_lower':tau(.95)-d['error'],'tau05_upper':tau(.95)+d['error'],'tau01_upper':tau(.99)+d['error'],'p_convolution':p,'p_lower':pl,'p_upper':pu,'p_method':method}

''' + code[end:]
    target=ROOT/'scripts/v3_revision/phase9_exact_v2.py'
    with target.open('x',encoding='utf-8') as f: f.write(code)
    code=(ROOT/'scripts/v3_revision/phase9_t1_exact.py').read_text(encoding='utf-8')
    code=code.replace('from phase9_exact import *','from phase9_exact_v2 import *').replace("ck=dest/'checkpoints'","ck=dest/'checkpoints_v2'")
    code=code.replace("'median_abs_p_diff':(g.p_convolution-g.mc_p).abs().median(),'max_abs_p_diff':(g.p_convolution-g.mc_p).abs().max()", "'median_abs_p_diff':(g.p_upper-g.mc_p).abs().median(),'max_abs_p_diff':(g.p_upper-g.mc_p).abs().max(),'share_mc_p_inside_bounds_plus_2SE':((g.mc_p >= g.p_lower-2*np.sqrt(g.mc_p*(1-g.mc_p)/g.mc_B)-1/g.mc_B)&(g.mc_p <= g.p_upper+2*np.sqrt(g.mc_p*(1-g.mc_p)/g.mc_B)+1/g.mc_B)).mean()")
    code=code.replace('p_lower/p_upper and threshold bounds expose this error;', 'For at most two active class terms, tail probabilities use unrounded hypergeometric tail convolution to preserve ties. For higher-dimensional fine-grid cases, p_lower/p_upper and threshold bounds expose discretization error;')
    target=ROOT/'scripts/v3_revision/phase9_t1_exact_v2.py'
    with target.open('x',encoding='utf-8') as f: f.write(code)
    print('Created',target,flush=True)
if __name__=='__main__': main()
