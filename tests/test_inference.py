"""Regression checks for the executed Phase 9 null and Phase 8 mergers."""
import itertools
import math
import numpy as np
import pytest
from dp_tabaudit.inference import exact_null, am2, bonferroni
from dp_tabaudit import _exact_null_phase9 as phase9


def test_original_18_allocations_one_sided_class():
    S=np.array([0,0,0,0,1,1,1,2,2]); correct=np.array([1,0,1,1,0,1,1,1,0],bool); original=np.array([1,1,0,0,1,0,0,1,1],bool)
    counts=phase9.profile(S,correct,original); choices=[list(itertools.combinations(np.flatnonzero(S==k),int(original[S==k].sum()))) for k in np.unique(S)]; observed=[]
    for pieces in itertools.product(*choices):
        member=np.zeros(len(S),bool); member[np.concatenate([np.asarray(x,int) for x in pieces])]=True
        observed.append(np.mean([correct[member&(S==k)].mean() for k in np.unique(S[member])])-np.mean([correct[~member&(S==k)].mean() for k in np.unique(S[~member])]))
    values=np.asarray(observed); assert len(values)==18
    for x in np.unique(values):
        r=exact_null(counts[:,0],counts[:,2],counts[:,1],x); tail=np.mean(values>=x-1e-12)
        assert r.null_mean==pytest.approx(values.mean(),abs=1e-12)
        assert r.null_var==pytest.approx(values.var(),abs=1e-12)
        assert r.p_lower-1e-12<=tail<=r.p_upper+1e-12
        assert r.method=='tails'
    assert exact_null(counts[:,0],counts[:,2],counts[:,1],0).null_mean!=0


CASES=[([4,3,2],[2,1,2],[3,2,1],.15,'tails'),([8,10,6],[4,5,3],[5,4,2],.12,'lattice'),([1002,1006,1018],[501,503,509],[480,510,490],.03,'grid')]


@pytest.mark.parametrize('N,m,C,observed,method',CASES)
def test_hypergeometric_mc_20000_within_3se(N,m,C,observed,method):
    B=20000; rng=np.random.default_rng(20261128+len(N)+sum(N)); counts=np.column_stack([N,C,m]); samples=np.zeros(B)
    # Independent construction of the side-specific balanced-accuracy statistic.
    km=np.count_nonzero(m); kn=np.count_nonzero(np.asarray(N)-m)
    for n,correct,member in counts:
        h=rng.hypergeometric(correct,n-correct,member,size=B)
        if member: samples+=h/(km*member)
        if n-member: samples-=(correct-h)/(kn*(n-member))
    r=exact_null(N,m,C,observed); p=np.mean(samples>=observed-1e-12); se=math.sqrt(p*(1-p)/B)
    assert r.p_lower-3*se-1/B<=p<=r.p_upper+3*se+1/B
    assert abs(samples.mean()-r.null_mean)<=3*math.sqrt(r.null_var/B)
    assert r.method==method
    if method=='grid':
        d=phase9.distribution(counts); active=sum(x['hi']>x['lo'] for x in phase9.parameters(counts))
        assert d['error']==active*5e-6


def test_deterministic_classes_and_general_alpha():
    r=exact_null([4,4],[2,2],[0,4],0,alpha=.01)
    assert r.p_lower==r.p_upper==1 and r.null_var==0 and r.tau_alpha==0
    assert exact_null([4,4],[2,2],[0,4],.01).p_upper==0


@pytest.mark.parametrize('p,a,b',[([.01,.02,.03],.04,.03),([.5,.6],1.,1.),([0.,1.],1.,0.),([.02],.04,.02)])
def test_mergers_hand_checked(p,a,b):
    assert am2(p)==pytest.approx(a)
    assert bonferroni(p)==pytest.approx(b)


@pytest.mark.parametrize('p',[[],[np.nan],[np.inf],[-.01],[1.01],[[.01,.02]]])
def test_mergers_reject_invalid_input(p):
    with pytest.raises(ValueError): am2(p)
    with pytest.raises(ValueError): bonferroni(p)


@pytest.mark.parametrize('N,m,C', [([0],[0],[0]),([4],[5],[1]),([4],[2],[5]),([4.5],[2],[1]),([4],[0],[1]),([4],[4],[1]),([4,4],[2],[1,1])])
def test_invalid_class_counts(N,m,C):
    with pytest.raises(ValueError): exact_null(N,m,C,0)
