# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2d_power.py --project-root D:\myproject
"""Phase 2d - effective-eps detection limit / power of the eps_hat instrument.

Reviewer R2 #7: eps_hat_op ~0 is uninformative unless we state the instrument's
detection limit. We characterise it GENERATOR-FREE using the extremal pure-eps-DP
membership channel, for which eps_hat is designed to recover eps exactly:

  member score  ~ Bernoulli(sigma(+eps))        (sigma = logistic)
  non-member    ~ Bernoulli(sigma(-eps)) = 1-sigma(eps)

The single-threshold test on this channel has (FPR,TPR) = (1-sigma(eps), sigma(eps)),
so eps_hat_point = log(sigma/(1-sigma)) = eps as n->inf. This is the TIGHTEST
eps-DP channel (worst-case membership attacker), so the eps it recovers is the most
optimistic the instrument can report at a given sample size -> a clean power / limit.

For each dataset's realistic MIA query sizes (n_pos,n_non) we sweep the true eps,
draw R channel realisations, compute the project's CP-bounded eps_hat_lower
(reusing compute_eps_hat.eps_hat_from_scores), and report:
  - power(eps) = Pr(eps_hat_lower > 0)
  - detection limit = smallest true eps with power >= 0.8
  - statistical ceiling at eps->inf (finite-sample cap on eps_hat_lower)
Writes outputs_v3/phase2d/.
"""
from __future__ import annotations
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import warnings; warnings.filterwarnings("ignore")
import sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

REPO=Path(_bdma_paths.path(r"D:\myproject"))
OUT=REPO/"outputs_v3"/"phase2d"; OUT.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location("che",str(REPO/"scripts"/"compute_eps_hat.py"))
che=importlib.util.module_from_spec(spec); spec.loader.exec_module(che)
eps_hat_from_scores=che.eps_hat_from_scores; cp=che.clopper_pearson_bounds

def sigmoid(x): return 1.0/(1.0+np.exp(-x))
import math
def _eps_at(tp,fp,n_pos,n_non,delta=1e-5,alpha=0.05):
    """CP-bounded eps_hat_lower at a single operating point (predict top group +).
    Matches compute_eps_hat.eps_hat_from_scores for a 2-level score (exact)."""
    best=-np.inf
    for (t,f,npos,nneg) in ((tp,fp,n_pos,n_non),(n_pos-tp,n_non-fp,n_pos,n_non)):
        tl,_=cp(t,npos,alpha); _,fu=cp(f,nneg,alpha)
        if fu>0 and tl>delta: best=max(best,math.log((tl-delta)/fu))
        if tl<1 and (1-fu-delta)>0: best=max(best,math.log((1-fu-delta)/(1-tl)))
    return max(best,0.0) if best!=-np.inf else 0.0

# realistic per-dataset MIA query sizes (n_pos = members, n_non = non-members)
SIZES={
 "acs_pums":(5000,5000),"uci_adult":(5000,5000),"uci_bank_marketing":(5000,5000),
 "oulad":(5000,5000),"uci_dropout":(3539,885),"uci_heart_disease":(207,90),
}
EPS_GRID=[0.0,0.02,0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.75,1.0,1.5,2.0,3.0,5.0,10.0]
R=400; SEED=20260814

def _eps_point(tp,fp,n_pos,n_non,delta=1e-5):
    best=-np.inf
    for (t,f,npos,nneg) in ((tp,fp,n_pos,n_non),(n_pos-tp,n_non-fp,n_pos,n_non)):
        tpr=t/npos; fpr=f/nneg
        if fpr>0 and tpr>delta: best=max(best,math.log((tpr-delta)/fpr))
        if tpr<1 and (1-fpr-delta)>0: best=max(best,math.log((1-fpr-delta)/(1-tpr)))
    return max(best,0.0) if best!=-np.inf else 0.0

rng=np.random.default_rng(SEED)
rows=[]
for ds,(npos,nnon) in SIZES.items():
    for eps in EPS_GRID:
        p1=sigmoid(eps); p0=1.0-p1
        tps=rng.binomial(npos,p1,size=R); fps=rng.binomial(nnon,p0,size=R)
        lows=np.array([_eps_at(int(tp),int(fp),npos,nnon) for tp,fp in zip(tps,fps)])
        pts=np.array([_eps_point(int(tp),int(fp),npos,nnon) for tp,fp in zip(tps,fps)])
        power=float(np.mean(lows>0.0))
        rows.append({"dataset":ds,"n_pos":npos,"n_non":nnon,"true_eps":eps,
                     "power_lower_gt0":power,
                     "eps_hat_lower_mean":float(lows.mean()),
                     "eps_hat_lower_lo":float(np.percentile(lows,2.5)),
                     "eps_hat_lower_hi":float(np.percentile(lows,97.5)),
                     "eps_hat_point_mean":float(pts.mean()),
                     "eps_hat_point_lo":float(np.percentile(pts,2.5)),
                     "eps_hat_point_hi":float(np.percentile(pts,97.5))})
df=pd.DataFrame(rows); df.to_csv(OUT/"power_effective_eps.csv",index=False)

# detection limit per dataset: smallest true eps with power>=0.8
lim=[]
for ds,(npos,nnon) in SIZES.items():
    s=df[df.dataset==ds].sort_values("true_eps")
    det=s[s.power_lower_gt0>=0.8]
    dl=float(det.true_eps.iloc[0]) if len(det) else np.nan
    det50=s[s.power_lower_gt0>=0.5]
    dl50=float(det50.true_eps.iloc[0]) if len(det50) else np.nan
    # statistical ceiling at eps->inf (perfect channel): TPR_lower(n,n)/FPR_upper(0,nnon)
    tl,_=cp(npos,npos); _,fu=cp(0,nnon)
    import math
    ceil=math.log((tl-1e-5)/fu) if fu>0 else np.nan
    lim.append({"dataset":ds,"n_pos":npos,"n_non":nnon,"det_limit_eps_pw80":dl,
                "det_limit_eps_pw50":dl50,"statistical_ceiling_eps":ceil})
lim=pd.DataFrame(lim); lim.to_csv(OUT/"power_detection_limit.csv",index=False)

print("="*96); print("PHASE 2d - EFFECTIVE-EPS DETECTION LIMIT of the eps_hat MIA instrument")
print("  extremal eps-DP membership channel (worst-case attacker); CP-bounded eps_hat_lower")
print("="*96)
print(f"{'dataset':20s} {'n_pos':>6s} {'n_non':>6s} {'det_eps(pw.80)':>14s} {'det_eps(pw.50)':>14s} {'stat_ceiling_eps':>16s}")
for _,r in lim.iterrows():
    print(f"{r.dataset:20s} {int(r.n_pos):>6d} {int(r.n_non):>6d} {r.det_limit_eps_pw80:>14.3f} {r.det_limit_eps_pw50:>14.3f} {r.statistical_ceiling_eps:>16.2f}")
print("\nPower curve (Pr[eps_hat_lower>0]) by true eps:")
piv=df.pivot(index="dataset",columns="true_eps",values="power_lower_gt0")
show=[0.1,0.2,0.3,0.5,0.75,1.0,2.0]
print(f"{'dataset':20s} "+" ".join(f"e={e:<4g}" for e in show))
for ds in SIZES:
    print(f"{ds:20s} "+" ".join(f"{piv.loc[ds,e]:>5.2f} " for e in show))
print("\nRecovered eps_hat_point (mean [95% across draws]) by true eps (sanity: ~= true eps for large n):")
for ds in ["acs_pums","uci_dropout","uci_heart_disease"]:
    s=df[df.dataset==ds]
    print(f"  {ds}:")
    for e in [0.2,0.5,1.0,2.0]:
        r=s[s.true_eps==e].iloc[0]
        print(f"    true_eps={e:<4g} point={r.eps_hat_point_mean:+.3f} [{r.eps_hat_point_lo:+.3f},{r.eps_hat_point_hi:+.3f}]  lower={r.eps_hat_lower_mean:+.3f}")
print("\nwrote power_effective_eps.csv, power_detection_limit.csv to",OUT)
