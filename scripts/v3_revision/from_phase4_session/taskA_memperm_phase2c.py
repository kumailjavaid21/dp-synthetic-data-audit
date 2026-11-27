# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/taskA_memperm_phase2c.py --project-root D:\myproject
"""(A) Membership-permutation null for the PRIMARY Phase-2c attribute-only axis.

Cohort = the published phase2c conditional-mode panel: outputs_v3/phase2c/C_grid_cells.csv
status==ok & not is_degenerate -> 986 cells across 49 (dataset,generator,sensitive_attr)
configs, 5 seeds. Published label-perm tau.05=0.011474, tau.01=0.046655; 5/49 configs above
tau.05, 1/49 above tau.01 (C_config_corner.csv, C_tau_values.csv).

OBSERVED advantages: the published qi_advantage per cell (exact) -> per-config mean = the
published panel. These drive the exceedance counts.

NULL: permute the member/non indicator WITHIN sensitive-attribute (S-class) strata, holding
each record's (Q,S) and the conditional-mode prediction FIXED. Per class c the number of
members n_mem_c is preserved, so the permuted member-correct count is Hypergeometric(
N=n_c, K=correct_c, n=n_mem_c) -- exact, no generator retraining. Balanced-accuracy advantage
recomputed per draw; tau = (1-alpha) quantile of the pooled draws.

Per-record (S, correctness) is reconstructed with the phase4 conditional-mode attacker
(load_cell + cm_fit_predict). Fidelity vs the published qi_advantage is reported: it is EXACT
on the categorical generators (mst/dp_aim/dp_privbayes, all datasets) and differs by <=~0.004
balanced-accuracy on the continuous-relaxation generators (dp_ctgan/dp_diffusion/pate_gan),
which is negligible for a pooled null quantile.

Writes outputs_v3/phase4/taskA_*.csv. Reuses cached synth only; no .tex edits.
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
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

REPO=Path(_bdma_paths.path(r"D:\myproject")); OUT=REPO/"outputs_v3"/"phase4"
SCR=Path(_bdma_paths.path(r"C:\Users\Kumail\AppData\Local\Temp\claude\680b45e8bf79f1ad\16c93cf4-35b8-4293-8d6c-6e1d9000a49f\scratchpad"))
src=(SCR/"phase4.py").read_text(encoding="utf-8"); cut=src.index('if "--smoke" in sys.argv')
P4={}; exec(compile(src[:cut],"phase4_defs","exec"),P4)
load_cell=P4["load_cell"]; cm_fit_predict=P4["cm_fit_predict"]; q_for=P4["q_for"]

B_PERM=2000; PERM_SEED=20260824
rng=np.random.default_rng(PERM_SEED)

# published panel -------------------------------------------------------------
gc=pd.read_csv(OUT.parent/"phase2c"/"C_grid_cells.csv")
ok=gc[(gc.status=="ok")&(~gc.is_degenerate.astype(bool))].copy()
LBL_TAU05, LBL_TAU01 = 0.011474, 0.046655           # C_tau_values.csv (label-perm)
cur_ds=pd.read_csv(OUT.parent/"phase2c"/"C_tau_per_dataset.csv").set_index("dataset")

def strat_null(ym,pm,yn,pn,B):
    """Stratified-within-S membership-permutation advantages (fixed predictions).
    Returns (observed_adv, draws[B])."""
    S=np.concatenate([ym,yn]); correct=(np.concatenate([pm,pn])==S).astype(np.int64)
    nm=len(ym); member=np.zeros(len(S),bool); member[:nm]=True
    classes=np.unique(S)
    # observed
    def bacc(mask):
        tot=0.0; cnt=0
        for cl in classes:
            m=mask&(S==cl); t=int(m.sum())
            if t>0: tot+=correct[m].sum()/t; cnt+=1
        return tot/cnt if cnt else np.nan
    obs=bacc(member)-bacc(~member)
    # null: per class hypergeometric
    mem_rate=np.zeros((B,len(classes))); non_rate=np.zeros((B,len(classes)))
    mem_valid=np.zeros(len(classes),bool); non_valid=np.zeros(len(classes),bool)
    for j,cl in enumerate(classes):
        idx=(S==cl); n_c=int(idx.sum()); corr_c=int(correct[idx].sum())
        n_mem_c=int(member[idx].sum()); n_non_c=n_c-n_mem_c
        mem_valid[j]=n_mem_c>0; non_valid[j]=n_non_c>0
        if n_mem_c>0 and n_non_c>0 and 0<corr_c<n_c:
            H=rng.hypergeometric(corr_c,n_c-corr_c,n_mem_c,size=B)
            mem_rate[:,j]=H/n_mem_c; non_rate[:,j]=(corr_c-H)/n_non_c
        else:  # degenerate class: rate is deterministic
            r=(corr_c/n_c) if n_c>0 else 0.0
            mem_rate[:,j]=r; non_rate[:,j]=r
    bm=mem_rate[:,mem_valid].mean(1) if mem_valid.any() else np.full(B,np.nan)
    bn=non_rate[:,non_valid].mean(1) if non_valid.any() else np.full(B,np.nan)
    return obs,(bm-bn)

# iterate the published cohort ------------------------------------------------
print("="*96); print("(A) MEMBERSHIP-PERMUTATION NULL — Phase-2c attribute-only axis (stratified within S)"); print("="*96,flush=True)
pooled=[]; perds={}; recon=[]; t0=time.time(); nproc=0; nfail=0
for r in ok.itertuples():
    c=load_cell(r.dataset,r.sensitive_attr,r.generator,float(r.epsilon),int(r.seed),q_for(r.dataset,r.sensitive_attr))
    if c is None: nfail+=1; continue
    pm,pn=cm_fit_predict(c["prof_s"],c["ys"],c["prof_m"],c["prof_n"],c["lv"],c["pv"])
    obs,draws=strat_null(c["ym"],pm,c["yn"],pn,B_PERM)
    pooled.append(draws); perds.setdefault(r.dataset,[]).append(draws)
    recon.append({"dataset":r.dataset,"generator":r.generator,"epsilon":r.epsilon,"seed":r.seed,
                  "sensitive_attr":r.sensitive_attr,"pub_adv":r.qi_advantage,"recon_adv":obs})
    nproc+=1
    if nproc%200==0: print(f"  {nproc} cells ({(time.time()-t0)/60:.1f}m)",flush=True)
print(f"  processed {nproc} cells, {nfail} unloadable ({(time.time()-t0)/60:.1f}m)",flush=True)

pooled=np.concatenate(pooled)
TAU05=float(np.quantile(pooled,0.95)); TAU01=float(np.quantile(pooled,0.99))
FPR05=float(np.mean(pooled>TAU05)); FPR01=float(np.mean(pooled>TAU01))
perds_tau={ds:(float(np.quantile(np.concatenate(v),0.95)),float(np.quantile(np.concatenate(v),0.99)),
               int(np.concatenate(v).size)) for ds,v in perds.items()}

# reconstruction fidelity -----------------------------------------------------
rec=pd.DataFrame(recon); rec["abs_err"]=(rec.recon_adv-rec.pub_adv).abs()
rec.to_csv(OUT/"taskA_recon_fidelity.csv",index=False)
clean=rec[rec.generator.isin(["mst","dp_aim","dp_privbayes"])]
print(f"\n[RECON FIDELITY vs published qi_advantage]  cells={len(rec)}")
print(f"  exact (<1e-6): {int((rec.abs_err<1e-6).sum())}/{len(rec)}   max|err|={rec.abs_err.max():.5f}  median|err|={rec.abs_err.median():.6f}")
print(f"  categorical gens (mst/aim/privbayes): exact {int((clean.abs_err<1e-6).sum())}/{len(clean)}  max|err|={clean.abs_err.max():.6f}")

print(f"\n[GLOBAL membership-perm tau]  pooled draws={pooled.size}")
print(f"  tau.05 = {TAU05:+.4f}   (label-perm tau.05 = {LBL_TAU05:+.4f})   delta={TAU05-LBL_TAU05:+.4f}")
print(f"  tau.01 = {TAU01:+.4f}   (label-perm tau.01 = {LBL_TAU01:+.4f})   delta={TAU01-LBL_TAU01:+.4f}")
print(f"  realized FPR @tau.05={FPR05:.4f}  @tau.01={FPR01:.4f}")

print(f"\n  {'dataset':20s} {'memb_tau.05':>11s} {'label_tau.05':>12s} {'delta':>8s}   {'memb_tau.01':>11s} {'label_tau.01':>12s}")
pdrows=[]
for ds in sorted(perds_tau):
    mt5,mt1,ndr=perds_tau[ds]; ct5=float(cur_ds.loc[ds,"tau05"]); ct1=float(cur_ds.loc[ds,"tau01"])
    print(f"  {ds:20s} {mt5:>+11.4f} {ct5:>+12.4f} {mt5-ct5:>+8.4f}   {mt1:>+11.4f} {ct1:>+12.4f}")
    pdrows.append({"dataset":ds,"memb_tau05":mt5,"memb_tau01":mt1,"label_tau05":ct5,"label_tau01":ct1,
                   "delta_tau05":mt5-ct5,"n_draws":ndr})
pd.DataFrame(pdrows).to_csv(OUT/"taskA_perdataset_tau.csv",index=False)

# 49-config exceedance counts (PUBLISHED observed per-config mean advantage) ---
cfg=ok.groupby(["dataset","generator","sensitive_attr"]).agg(n=("qi_advantage","size"),
        mean_adv=("qi_advantage","mean")).reset_index()
cfg["ds_memb_tau05"]=cfg.dataset.map(lambda d: perds_tau[d][0])
cfg["ds_memb_tau01"]=cfg.dataset.map(lambda d: perds_tau[d][1])
cfg["gt_global_memb05"]=cfg.mean_adv>TAU05
cfg["gt_global_memb01"]=cfg.mean_adv>TAU01
cfg["gt_ds_memb05"]=cfg.mean_adv>cfg.ds_memb_tau05
cfg["gt_ds_memb01"]=cfg.mean_adv>cfg.ds_memb_tau01
cfg["gt_global_label05"]=cfg.mean_adv>LBL_TAU05
cfg["gt_global_label01"]=cfg.mean_adv>LBL_TAU01
cfg=cfg.sort_values("mean_adv",ascending=False)
cfg.to_csv(OUT/"taskA_config_exceedance.csv",index=False)

print(f"\n[49-CONFIG EXCEEDANCE]  (observed = published per-config mean qi_advantage)")
print(f"  published label-perm:        above tau.05 = {int(cfg.gt_global_label05.sum())}/49   above tau.01 = {int(cfg.gt_global_label01.sum())}/49")
print(f"  membership-perm GLOBAL tau:  above tau.05 = {int(cfg.gt_global_memb05.sum())}/49   above tau.01 = {int(cfg.gt_global_memb01.sum())}/49")
print(f"  membership-perm PER-DATASET: above tau.05 = {int(cfg.gt_ds_memb05.sum())}/49   above tau.01 = {int(cfg.gt_ds_memb01.sum())}/49")
print(f"\n  configs above membership-perm GLOBAL tau.05:")
for _,x in cfg[cfg.gt_global_memb05].iterrows():
    tag="  >tau.01" if x.gt_global_memb01 else ""
    print(f"    {x.dataset}/{x.generator}/{x.sensitive_attr}: mean_adv={x.mean_adv:+.4f} (n={int(x.n)}){tag}")

pd.DataFrame([{"instrument":"attribute_only_cm_phase2c","perm":"membership_within_S_strata",
  "n_cells":nproc,"n_draws":int(pooled.size),"memb_tau05":TAU05,"memb_tau01":TAU01,
  "label_tau05":LBL_TAU05,"label_tau01":LBL_TAU01,"delta_tau05":TAU05-LBL_TAU05,
  "fpr05":FPR05,"fpr01":FPR01,"n_configs":len(cfg),
  "above_label_tau05":int(cfg.gt_global_label05.sum()),"above_label_tau01":int(cfg.gt_global_label01.sum()),
  "above_memb_global_tau05":int(cfg.gt_global_memb05.sum()),"above_memb_global_tau01":int(cfg.gt_global_memb01.sum()),
  "above_memb_ds_tau05":int(cfg.gt_ds_memb05.sum()),"above_memb_ds_tau01":int(cfg.gt_ds_memb01.sum()),
  "recon_exact_frac":float((rec.abs_err<1e-6).mean()),"recon_max_abserr":float(rec.abs_err.max())}]
 ).to_csv(OUT/"taskA_summary.csv",index=False)
print("\nwrote taskA_summary.csv, taskA_perdataset_tau.csv, taskA_config_exceedance.csv, taskA_recon_fidelity.csv")
