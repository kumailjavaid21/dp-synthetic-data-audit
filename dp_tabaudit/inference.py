"""Exact conditional membership inference and dependence-robust p-mergers.

The null fixes scored classes, correctness outcomes, class sizes and the
member count in each class. Membership is permuted within each scored class.
Dynamic class/denominator selection requires a different null and is outside
this API. See results/phase9/T1_exact_null for the manuscript validation.
"""
from typing import NamedTuple
import numpy as np
from . import _exact_null_phase9 as _phase9


class ExactNullResult(NamedTuple):
    p_lower: float
    p_upper: float
    tau_alpha: float
    null_mean: float
    null_var: float
    method: str


def exact_null(N_k, m_k, C_k, adv_obs, alpha=0.05):
    """Return conditional one-sided p bounds, threshold, moments and method.

    Parameters
    ----------
    N_k : one-dimensional integer array
        Pooled record count of each scored class; strictly positive.
    m_k : one-dimensional integer array
        Member counts in those classes, between zero and N_k inclusive.
    C_k : one-dimensional integer array
        Pooled correct-prediction counts, between zero and N_k inclusive.
    adv_obs : finite float
        Observed member minus nonmember balanced accuracy. Each side uses
        its own number of present classes; one-sided classes are supported.
    alpha : float in (0, 1)
        Upper-tail threshold level, default .05.

    Returns
    -------
    ExactNullResult
        Unpacks as (p_lower, p_upper, tau_alpha, null_mean, null_var, method).
        Use p_upper for conservative inference. Method is 'tails' for at
        most two active hypergeometric terms, otherwise 'lattice' or 'grid'.

    Notes
    -----
    The executed Phase 9 function bodies are preserved in
    ``_exact_null_phase9.py``. Dense rational support is used up to 250,000
    lattice positions. Otherwise each active class is rounded to a 1e-5
    grid with deterministic support error exactly K_act * 5e-6. No sampling
    is used. Probabilities are floating-point, not symbolic rational values.

    tau_alpha is the same point quantile used in Phase 9. When its internal
    support is rounded, the quantile lies within +/- K_act*5e-6; add that
    bound for a conservative threshold. The 'tails' branch makes p-values
    unrounded, but its threshold still uses the same internal support and
    can retain that quantile bound. Means and variances use the closed-form
    hypergeometric moments, including deterministic and one-sided terms.
    """
    values=[]
    for name,array in [('N_k',N_k),('m_k',m_k),('C_k',C_k)]:
        a=np.asarray(array)
        if a.ndim!=1 or not len(a): raise ValueError(f'{name} must be a nonempty one-dimensional integer array')
        if not np.issubdtype(a.dtype,np.number) or not np.isfinite(a).all() or not np.equal(a,np.floor(a)).all(): raise ValueError(f'{name} must contain finite integers')
        if np.any(a>np.iinfo(np.int64).max) or np.any(a<0): raise ValueError(f'{name} is outside the supported nonnegative int64 range')
        values.append(a.astype(np.int64))
    N,m,C=values
    if not (len(N)==len(m)==len(C)): raise ValueError('Class arrays must have equal lengths')
    if np.any(N<=0) or np.any(m>N) or np.any(C>N): raise ValueError('Require N_k>0 and 0<=m_k,C_k<=N_k')
    if not np.any(m>0) or not np.any(N-m>0): raise ValueError('Both member and nonmember sides must contain records')
    if not np.isfinite(adv_obs): raise ValueError('adv_obs must be finite')
    if not np.isfinite(alpha) or not 0<alpha<1: raise ValueError('alpha must be in (0,1)')
    d=_phase9.distribution(np.column_stack([N,C,m])); r=_phase9.result(d,float(adv_obs))
    index=min(len(d['pmf'])-1,int(np.searchsorted(np.cumsum(d['pmf']),1-alpha)))
    threshold=d['x0']+index*d['step']
    method='tails' if r['p_method'].startswith('unrounded') else ('lattice' if d['mode']=='exact rational lattice' else 'grid')
    return ExactNullResult(r['p_lower'],r['p_upper'],float(threshold),float(d['mean']),float(d['variance']),method)


def _pvalues(pvals):
    p=np.asarray(pvals,dtype=float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('pvals must be a nonempty one-dimensional array of finite values in [0,1]')
    return p


def am2(pvals):
    """Return min(1, 2*mean(p)); valid under arbitrary dependence."""
    return min(1.,2*float(_pvalues(pvals).mean()))


def bonferroni(pvals):
    """Return min(1, S*min(p)); valid under arbitrary dependence."""
    p=_pvalues(pvals)
    return min(1.,len(p)*float(p.min()))
