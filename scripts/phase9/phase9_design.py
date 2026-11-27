# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_design.py --project-root D:\myproject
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


def multivariate(colors,n,rng):
    colors=np.asarray(colors,dtype=np.int64)
    if colors.ndim==1: raise ValueError('Use a batch of population rows')
    remaining=np.full(len(colors),n,dtype=np.int64); total=colors.sum(1); answer=np.zeros_like(colors)
    for k in range(colors.shape[1]-1):
        good=colors[:,k]; bad=total-good; active=remaining>0; draw=np.zeros(len(colors),dtype=np.int64)
        if active.any(): draw[active]=rng.hypergeometric(good[active],bad[active],remaining[active])
        answer[:,k]=draw; remaining-=draw; total-=good
    answer[:,-1]=remaining; return answer


def categories(S,correct):
    labels,codes=np.unique(S,return_inverse=True); bit=(np.asarray(correct,np.int64)*(2**np.arange(correct.shape[1]))).sum(1); encoded=codes*32+bit; values,counts=np.unique(encoded,return_counts=True)
    return counts,values//32,((values[:,None]%32)&(2**np.arange(5)))>0,labels


def reduce_counts(member,nonmember,classcodes,hits):
    # Return B x 5 seed advantages, plus sufficient per-class counts B x 5 x K.
    B=len(member[0]); K=int(max(classcodes))+1; nm=np.zeros((B,5,K),int); nn=np.zeros_like(nm); cm=np.zeros_like(nm); cn=np.zeros_like(nm)
    for j in range(5):
        for k in range(K):
            ix=classcodes==k; nm[:,j,k]=member[j][:,ix].sum(1); nn[:,j,k]=nonmember[j][:,ix].sum(1); cm[:,j,k]=member[j][:,ix]@hits[ix,j].astype(int); cn[:,j,k]=nonmember[j][:,ix]@hits[ix,j].astype(int)
    am=np.divide(cm,nm,out=np.zeros_like(cm,float),where=nm>0).sum(2)/(nm>0).sum(2); an=np.divide(cn,nn,out=np.zeros_like(cn,float),where=nn>0).sum(2)/(nn>0).sum(2)
    return am-an,nm,nn,cm,cn


def design_draws(colors,classcodes,hits,h,design,B,rng,return_counts=False):
    population=np.broadcast_to(colors,(B,len(colors))); members=[]; nonmembers=[]
    if design.startswith('shared'):
        held=multivariate(population,h,rng); rest=population-held
        for j in range(5): nonmembers.append(held); members.append(multivariate(rest,h,rng))
    elif design=='overlapping':
        fakepool=multivariate(population,3*h,rng); rest=population-fakepool
        for j in range(5): nonmembers.append(multivariate(fakepool,h,rng)); members.append(multivariate(rest,h,rng))
    elif design=='independent':
        rest=population.copy()
        for j in range(5):
            m=multivariate(rest,h,rng); rest-=m; n=multivariate(rest,h,rng); rest-=n; members.append(m); nonmembers.append(n)
    else: raise ValueError(design)
    result=reduce_counts(members,nonmembers,classcodes,hits)
    return result if return_counts else result[0].mean(1)
