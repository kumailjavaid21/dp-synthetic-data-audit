# Produces: outputs_v3/phase8/; original algorithms retained.
# Run: python scripts/phase8/phase8_engine.py --project-root D:\myproject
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
from threadpoolctl import threadpool_limits
from phase8_common import *

def conditional_means(cells,strata,B,rng_seed,cachepath):
    # cells: list of {config, S, correct, member, observed}. Config means use
    # every evaluated epsilon cell of THIS seed, with one common relabeling.
    configs=sorted({r['config'] for r in cells}); member=np.asarray(cells[0]['member'],bool); strata=np.asarray(strata); n=len(member); counts={c:sum(r['config']==c for r in cells) for c in configs}
    if Path(cachepath).exists():
        a=arrays(cachepath,['configs','draws','observed','identity','B','rng_seed','dynamic'])
        if a['configs'].tolist()!=configs or int(a['B'])!=B or int(a['rng_seed'])!=rng_seed: raise RuntimeError('Null checkpoint mismatch')
        return configs,a['observed'],a['draws'],a['identity'],bool(a['dynamic'])
    if len(strata)!=n or any(not np.array_equal(r['member'],member) for r in cells): raise RuntimeError('Member record alignment mismatch')
    W=np.zeros((n,len(configs))); offset=np.zeros(len(configs)); D=np.zeros_like(W); obs=np.zeros(len(configs)); dynamic=False; ref=None
    stratum_indices=[np.flatnonzero(strata==c) for c in np.unique(strata)]
    for r in cells:
        j=configs.index(r['config']); S=np.asarray(r['S']); correct=np.asarray(r['correct'],float); actual=stat(S,correct,member)
        if abs(actual-float(r['observed']))>=1e-9: raise RuntimeError('Cached cell observed statistic mismatch')
        obs[j]+=actual/counts[r['config']]; D[:,j]+=correct/counts[r['config']]
        if any(len(np.unique(S[ix]))>1 for ix in stratum_indices): dynamic=True
        km=len(np.unique(S[member])); kn=len(np.unique(S[~member]))
        for cl in np.unique(S):
            ix=S==cl; nm=int(member[ix].sum()); nn=int((~member[ix]).sum()); am=1/nm/km if nm else 0.; an=1/nn/kn if nn else 0.
            W[ix,j]+=correct[ix]*(am+an)/counts[r['config']]; offset[j]+=correct[ix].sum()*an/counts[r['config']]
        if ref is None: ref=S.copy()
    if dynamic and any(not np.array_equal(np.asarray(r['S']),ref) for r in cells): raise RuntimeError('Dynamic coded labels must match across the seed cells')
    def dynamic_stat(mask):
        am=np.zeros((len(mask),len(configs))); an=np.zeros_like(am); km=np.zeros(len(mask)); kn=np.zeros(len(mask))
        for cl in np.unique(ref):
            ix=np.flatnonzero(ref==cl); mm=mask[:,ix]; nm=mm.sum(1); nn=len(ix)-nm; hit=mm@D[ix]; total=D[ix].sum(0); vm=nm>0; vn=nn>0
            am[vm]+=hit[vm]/nm[vm,None]; an[vn]+=(total-hit[vn])/nn[vn,None]; km+=vm; kn+=vn
        return am/km[:,None]-an/kn[:,None]
    identity=dynamic_stat(member.astype(float)[None,:])[0] if dynamic else member.astype(float)@W-offset
    if np.max(np.abs(identity-obs))>=1e-9: raise RuntimeError('Identity permutation mean gate failed')
    rng=np.random.default_rng(rng_seed); draws=np.empty((B,len(configs)))
    with threadpool_limits(limits=2):
        for b0 in range(0,B,250):
            mask=masks(member,strata,rng,min(250,B-b0)); draws[b0:b0+len(mask)]=dynamic_stat(mask) if dynamic else mask@W-offset
    zout(cachepath,configs=np.array(configs),observed=obs,draws=draws,identity=identity,B=B,rng_seed=rng_seed,dynamic=dynamic)
    return configs,obs,draws,identity,dynamic
