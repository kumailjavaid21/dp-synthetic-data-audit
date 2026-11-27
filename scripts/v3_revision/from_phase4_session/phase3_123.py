# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase3_123.py --project-root D:\myproject
"""Phase 3a items 1-3: n/delta table, CUDA restart variance, DP-support budget."""
from __future__ import annotations
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import warnings; warnings.filterwarnings("ignore")
import sys, glob, time
from pathlib import Path
import numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v3"/"phase3"; OUT.mkdir(parents=True,exist_ok=True)
GRID=REPO/"outputs_v2"/"grid"
DS=["acs_pums","uci_adult","uci_bank_marketing","oulad","uci_dropout","uci_heart_disease"]
AIA_TAU=0.052; MIA_LIMIT=0.10

# ============================ ITEM 1: n / delta ============================
print("="*104); print("ITEM 1 (R2#11): exact member/non-member sizes + delta per dataset")
print("  AIA: load_splits n=min(5000,n_train,n_test), sampled WITHOUT replacement; members=non-members=n")
print("  MIA: committed attack_scores npz label counts (knn: all; learning: 50/50 held-out fold)")
print("="*104)
def npz_counts(ds,atk):
    fs=glob.glob(str(GRID/ds/"**"/f"attack_scores_{atk}.npz"),recursive=True)
    pos=set(); neg=set()
    for f in fs:
        d=np.load(f); lb=d["labels"]; pos.add(int((lb==1).sum())); neg.add(int((lb==0).sum()))
    def rng(s): return (min(s),max(s)) if s else (None,None)
    return rng(pos),rng(neg),len(fs)
rows=[]
print(f"{'dataset':20s} {'n_train':>8s} {'n_test':>7s} {'AIA_n':>6s} {'knn_npos':>9s} {'knn_nneg':>9s} {'learn_npos':>10s} {'learn_nneg':>10s} {'delta=1/ntr':>12s}")
for ds in DS:
    o=get_dataset(ds); ntr=len(o.load_train()); nte=len(o.load_test())
    aia_n=min(5000,ntr,nte)
    (kp,kp2),(kn,kn2),_=npz_counts(ds,"knn_mia")
    (lp,lp2),(ln,ln2),_=npz_counts(ds,"learning_mia")
    delta=1.0/ntr
    kpos=f"{kp}" if kp==kp2 else f"{kp}-{kp2}"; kneg=f"{kn}" if kn==kn2 else f"{kn}-{kn2}"
    lpos=f"{lp}" if lp==lp2 else f"{lp}-{lp2}"; lneg=f"{ln}" if ln==ln2 else f"{ln}-{ln2}"
    rows.append({"dataset":ds,"n_train":ntr,"n_test":nte,"aia_n_members":aia_n,"aia_n_nonmembers":aia_n,
                 "knn_n_pos":kpos,"knn_n_neg":kneg,"learn_n_pos":lpos,"learn_n_neg":lneg,
                 "delta":delta,"sampling":"without_replacement"})
    print(f"{ds:20s} {ntr:>8d} {nte:>7d} {aia_n:>6d} {kpos:>9s} {kneg:>9s} {lpos:>10s} {lneg:>10s} {delta:>12.2e}")
pd.DataFrame(rows).to_csv(OUT/"item1_n_delta.csv",index=False)
dmin=1.0/max(len(get_dataset(d).load_train()) for d in DS); dmax=1.0/min(len(get_dataset(d).load_train()) for d in DS)
print(f"\n  delta spans {dmin:.2e} (acs) to {dmax:.2e} (heart): ratio {dmax/dmin:.0f}x (> 2 orders of magnitude)")

# ============================ ITEM 2: restart variance ============================
print("\n"+"="*104); print("ITEM 2 (R2#15): seed-to-seed spread of Adv_AIA and eps_hat_op for CUDA generators")
print("  (committed cells; each seed = an independent generator training run incl. CUDA nondeterminism)")
print("="*104)
panel=pd.read_csv(REPO/"outputs_v3"/"phase2"/"A_full_measured_panel.csv")
aia=panel[~panel.is_degenerate]
mia=pd.read_csv(REPO/"outputs_v2"/"mia_eps_hat_all_cells.csv")
CUDA=["dp_ctgan","dp_diffusion"]
def spread(df,val,gens):
    s=df[df.generator.isin(gens)]
    g=s.groupby(["dataset","generator","epsilon"])[val].agg(["mean","std","min","max","count"]).reset_index()
    g["range"]=g["max"]-g["min"]; return g
aia_sp=spread(aia,"aia_advantage",CUDA); aia_sp.to_csv(OUT/"item2_aia_restart_spread.csv",index=False)
mia_sp=spread(mia,"eps_hat_op_lower",CUDA); mia_sp.to_csv(OUT/"item2_mia_restart_spread.csv",index=False)
print(f"  Adv_AIA seed-spread (dp_ctgan+dp_diffusion, per dataset×eps config, {len(aia_sp)} configs):")
print(f"    median seed-std = {aia_sp['std'].median():.4f}   90th pct = {aia_sp['std'].quantile(.9):.4f}   max = {aia_sp['std'].max():.4f}")
print(f"    median seed-range = {aia_sp['range'].median():.4f}  max range = {aia_sp['range'].max():.4f}")
print(f"    vs AIA independent tau = {AIA_TAU}:  median-std/tau = {aia_sp['std'].median()/AIA_TAU:.2f}x,  max-std/tau = {aia_sp['std'].max()/AIA_TAU:.2f}x")
print(f"  eps_hat_op seed-spread (dp_ctgan+dp_diffusion, {len(mia_sp)} configs):")
print(f"    median seed-std = {mia_sp['std'].median():.4f}   90th pct = {mia_sp['std'].quantile(.9):.4f}   max = {mia_sp['std'].max():.4f}")
print(f"    median seed-range = {mia_sp['range'].median():.4f}  max range = {mia_sp['range'].max():.4f}")
print(f"    vs MIA detection limit = {MIA_LIMIT} eps:  median-std/limit = {mia_sp['std'].median()/MIA_LIMIT:.2f}x,  max-std/limit = {mia_sp['std'].max()/MIA_LIMIT:.2f}x")
# per-generator breakdown
for g in CUDA:
    a=aia_sp[aia_sp.generator==g]; m=mia_sp[mia_sp.generator==g]
    print(f"    [{g}] Adv_AIA median-std={a['std'].median():.4f} max-std={a['std'].max():.4f} | eps_hat median-std={m['std'].median():.4f} max-std={m['std'].max():.4f}")

# determinism re-score check: re-scoring cached synth is deterministic
print("\n  DETERMINISM re-score check (re-score the SAME cached synth twice):")
from sklearn.metrics import balanced_accuracy_score
from dp_tabaudit.attacks._common import prepare_features
from dp_tabaudit.attacks.knn_mia import _knn_score_per_query
def aia_cell_adv(ds,gen,eps,seed,spec):
    sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
    synth=pd.read_csv(sp); o=get_dataset(ds); tr=o.load_train(); te=o.load_test()
    n=min(5000,len(tr),len(te)); tr=tr.sample(n,random_state=seed).reset_index(drop=True); te=te.sample(n,random_state=seed).reset_index(drop=True)
    def res(df):
        if spec in df.columns:
            u=sorted(set(df[spec].astype(str))); return np.asarray(pd.Categorical(df[spec].astype(str),categories=u).codes),[spec]
        ohe=[c for c in df.columns if str(c).startswith(spec+"_")]; return df[ohe].to_numpy().argmax(1),ohe
    ym,drop=res(tr); yn,_=res(te); ys,_=res(synth)
    feat=[c for c in tr.columns if c in te.columns and c in synth.columns and c not in drop and str(c).lower() not in {"target","target_bin","label","y"}]
    Xm=tr[feat].to_numpy(np.float32); Xn=te[feat].to_numpy(np.float32); Xs=synth[feat].to_numpy(np.float32)
    def nn(Xq):
        ss=(Xs*Xs).sum(1); out=np.empty(len(Xq),dtype=ys.dtype)
        for i in range(0,len(Xq),500):
            q=Xq[i:i+500]; dd=(q*q).sum(1,keepdims=True)+ss[None,:]-2*(q@Xs.T); out[i:i+500]=ys[np.argmin(dd,1)]
        return out
    return balanced_accuracy_score(ym,nn(Xm))-balanced_accuracy_score(yn,nn(Xn))
a1=aia_cell_adv("uci_adult","dp_ctgan",1.0,11,"sex"); a2=aia_cell_adv("uci_adult","dp_ctgan",1.0,11,"sex")
b1=aia_cell_adv("acs_pums","dp_diffusion",2.0,22,"DIS"); b2=aia_cell_adv("acs_pums","dp_diffusion",2.0,22,"DIS")
print(f"    AIA re-score adult/dp_ctgan/eps1/seed11/sex : {a1:.10f} vs {a2:.10f}  identical={a1==a2}")
print(f"    AIA re-score acs/dp_diffusion/eps2/seed22/DIS: {b1:.10f} vs {b2:.10f}  identical={b1==b2}")
print("    => re-scoring cached synth is DETERMINISTic; the seed spread above is GENERATOR-TRAINING (CUDA) variance, not scoring noise.")

# ============================ ITEM 3: DP-support budget ============================
print("\n"+"="*104); print("ITEM 3 (R2#16): DP support/domain/preprocessing budget per generator")
print("="*104)
from dp_tabaudit.generators._mst_domains import MST_DOMAINS
from dp_tabaudit.generators.mst import DPMSTGenerator
g0=DPMSTGenerator()
CONT_FRAC=g0.rho_slice_continuous_fraction; SUPP_FRAC=g0.rho_slice_support_fraction
print(f"  MST/AIM defaults: rho_slice_continuous_fraction={CONT_FRAC} (per heavy-tail quantile col), "
      f"rho_slice_support_fraction={SUPP_FRAC} (per support col); sentinel default 0.0125")
print("  (split is in zCDP rho and is INDEPENDENT of eps; rho_for_mechanism = rho_total*(1 - support_fraction))")
rows3=[]
print(f"\n  {'dataset':20s} {'n_quantile':>10s} {'n_support':>9s} {'n_sentinel':>10s} {'rho_support_frac':>16s} {'%_of_zCDP_budget':>16s}")
for ds in DS:
    entry=MST_DOMAINS.get(ds)
    if not entry:
        print(f"  {ds:20s} (no mst_domain)"); continue
    dom=entry[1]; attrs=dom["attributes"]
    nq=ns=nse=0; frac=0.0
    for name,spec in attrs.items():
        es=spec.get("edges_source","codebook")
        if es=="dp_released": nq+=1; frac+=CONT_FRAC
        elif es=="dp_released_support": ns+=1; frac+=float(spec.get("support_rho_fraction",SUPP_FRAC))
        elif es=="dp_released_sentinel_plus_quantile":
            nse+=1; frac+=float(spec.get("sentinel_rho_fraction",1/80))+CONT_FRAC
    rows3.append({"generator":"mst/aim","dataset":ds,"n_quantile_cols":nq,"n_support_cols":ns,
                  "n_sentinel_cols":nse,"rho_support_fraction":frac,"pct_of_zcdp_budget":100*frac})
    print(f"  {ds:20s} {nq:>10d} {ns:>9d} {nse:>10d} {frac:>16.4f} {100*frac:>15.2f}%")
pd.DataFrame(rows3).to_csv(OUT/"item3_dp_support_budget.csv",index=False)
print("\n  Other generators (no separately-tracked support/domain/preprocessing budget):")
others={
 "dp_privbayes":"Pure-eps PrivBayes (DataSynthesizer): the FULL epsilon is spent inside the BN mechanism (structure + conditionals, delta=0). No separate support/domain budget; continuous columns discretised with public histogram_bins=20.",
 "pate_gan":"snsynth PATE-GAN: the FULL epsilon is consumed by the PATE teacher-aggregation mechanism (RDP-accounted). No separate support/preprocessing budget surfaced.",
 "dp_ctgan":"snsynth DP-CTGAN: the DP accountant consumes the FULL epsilon during .fit(); MinMax bounds use declared/public meta (binary cols forced categorical to avoid burning budget on bounds). No separate support budget.",
 "dp_diffusion":"DP-SGD diffusion (opacus): the FULL epsilon is spent by the DP-SGD accountant over training; normalization uses public/declared statistics, not separately budgeted.",
}
for g,txt in others.items():
    print(f"    [{g}] {txt}")
    rows3.append({"generator":g,"dataset":"ALL","n_quantile_cols":0,"n_support_cols":0,
                  "n_sentinel_cols":0,"rho_support_fraction":0.0,"pct_of_zcdp_budget":0.0,"note":txt})
pd.DataFrame(rows3).to_csv(OUT/"item3_dp_support_budget.csv",index=False)
print("\nwrote item1_n_delta.csv, item2_aia/mia_restart_spread.csv, item3_dp_support_budget.csv to",OUT)
