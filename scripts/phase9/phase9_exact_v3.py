# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_exact_v3.py --project-root D:\myproject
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
from fractions import Fraction
from scipy.stats import hypergeom,norm
from scipy.signal import fftconvolve


def profile(S,correct,member):
    S=np.asarray(S); correct=np.asarray(correct,bool); member=np.asarray(member,bool)
    return np.array([[int((S==k).sum()),int(correct[S==k].sum()),int(member[S==k].sum())] for k in np.unique(S)],dtype=np.int64)


def parameters(counts):
    counts=np.asarray(counts,int); km=int(np.count_nonzero(counts[:,2])); kn=int(np.count_nonzero(counts[:,0]-counts[:,2])); rows=[]
    for N,C,m in counts:
        N=int(N); C=int(C); m=int(m); n=N-m
        am=Fraction(1,km*m) if m else Fraction(0); an=Fraction(1,kn*n) if n else Fraction(0)
        a=am+an; b=-C*an; mean=float(a)*m*C/N+float(b)
        variance=float(a)**2*m*(C/N)*(1-C/N)*(N-m)/(N-1) if N>1 else 0.
        rows.append({'N':N,'C':C,'m':m,'n':n,'a':a,'b':b,'mean':mean,'variance':variance,'lo':max(0,m-(N-C)),'hi':min(m,C)})
    return rows


def distribution(counts,grid=1e-5,max_lattice=250000):
    rows=parameters(counts); x0=sum((r['a']*r['lo']+r['b'] for r in rows),Fraction(0)); active=[r for r in rows if r['hi']>r['lo']]
    L=1
    for r in active:
        L=math.lcm(L,r['a'].denominator)
        if L.bit_length()>80: break
    exact=L.bit_length()<=80
    if active and exact:
        numer=[int(r['a']*L) for r in active]; g=math.gcd(*numer); step=Fraction(g,L)
        width=sum(int(r['a']/step)*(r['hi']-r['lo']) for r in active)
        exact=width<=max_lattice
    elif not active: step=Fraction(1); width=0
    if not exact: step=grid
    unit=float(step); err=0. if exact else len(active)*unit/2
    pmf=np.array([1.])
    for r in active:
        h=np.arange(r['lo'],r['hi']+1); p=hypergeom.pmf(h,r['N'],r['C'],r['m']); p/=p.sum()
        if exact: ix=(h-r['lo'])*int(r['a']/step)
        else: ix=np.rint(float(r['a'])*(h-r['lo'])/unit).astype(np.int64)
        component=np.bincount(ix,weights=p,minlength=int(ix[-1])+1)
        if len(p)<=8 and len(pmf)>1:
            combined=np.zeros(len(pmf)+len(component)-1)
            for shift,probability in zip(ix,p): combined[int(shift):int(shift)+len(pmf)]+=probability*pmf
            pmf=combined
        else: pmf=fftconvolve(pmf,component) if len(pmf)*len(component)>100000 else np.convolve(pmf,component)
        pmf=np.maximum(pmf,0); pmf/=pmf.sum()
    return {'counts':np.asarray(counts,int),'pmf':pmf,'x0':float(x0),'step':unit,'error':err,'mode':'exact rational lattice' if exact else 'bounded fine-grid convolution','mean':sum(r['mean'] for r in rows),'variance':sum(r['variance'] for r in rows),'rare_variance':sum(r['variance'] for r in rows if r['N']<10),'n_rare_classes':sum(r['N']<10 for r in rows),'K_m':int(np.count_nonzero(np.asarray(counts)[:,2])),'K_n':int(np.count_nonzero(np.asarray(counts)[:,0]-np.asarray(counts)[:,2])),'normal_tau05':sum(r['mean'] for r in rows)+norm.ppf(.95)*math.sqrt(sum(r['variance'] for r in rows))}


def result(d,observed):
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
            second_h=np.arange(s['lo'],s['hi']+1); second_p=hypergeom.pmf(second_h,s['N'],s['C'],s['m']); second_p/=second_p.sum(); second_tail=np.cumsum(second_p[::-1])[::-1]; positions=needed-s['lo']; tail=np.ones(len(positions)); tail[positions>=len(second_tail)]=0.; interior=(positions>0)&(positions<len(second_tail)); tail[interior]=second_tail[positions[interior]]; p=float(weights@tail)
        p=min(1.,max(0.,p)); pl=pu=p; method='unrounded exact hypergeometric tail convolution'
    return {'tau05':tau(.95),'tau01':tau(.99),'tau05_lower':tau(.95)-d['error'],'tau05_upper':tau(.95)+d['error'],'tau01_upper':tau(.99)+d['error'],'p_convolution':p,'p_lower':pl,'p_upper':pu,'p_method':method}


def hyper_mc(counts,B,rng):
    draws=np.zeros(B)
    for r in parameters(counts): draws+=float(r['a'])*rng.hypergeometric(r['C'],r['N']-r['C'],r['m'],size=B)+float(r['b'])
    return draws
