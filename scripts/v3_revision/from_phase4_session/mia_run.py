# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_run.py --project-root D:\myproject
"""Synth-MIA ensemble orchestrator: runs 6 dataset blocks in parallel, then aggregates
pooled ensemble membership-permutation null (tau.05/.01 + realized FPR), per-attack
metrics, ensemble by (dataset,generator), CP eps_hat (best single + ensemble), identity
+ spike positive controls, and the verdict. Writes outputs_v3/phase4/mia_*.csv."""
from __future__ import annotations
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import warnings; warnings.filterwarnings("ignore")
import sys, time, os, subprocess, shutil
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0,_bdma_paths.path(r"C:/Users/Kumail/AppData/Local/Temp/claude/680b45e8bf79f1ad/16c93cf4-35b8-4293-8d6c-6e1d9000a49f/scratchpad"))
import mia_lib as M
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
SCR=Path(_bdma_paths.path(r"C:/Users/Kumail/AppData/Local/Temp/claude/680b45e8bf79f1ad/16c93cf4-35b8-4293-8d6c-6e1d9000a49f/scratchpad"))
PY=_bdma_paths.path(r"D:\myproject\venv_scratch_6i1\Scripts\python.exe"); BLOCK=SCR/"mia_block.py"
OUT=Path(_bdma_paths.path(r"D:/myproject"))/"outputs_v3"/"phase4"; BLK=OUT/"mia_blocks"
DATASETS=["acs_pums","uci_adult","uci_bank_marketing","oulad","uci_dropout","uci_heart_disease"]
STABLE=["DCR","DCRDiff","LOGAN","DPI","MC","Classifier","LocalNeighborhood"]
K=4; TIMEOUT=6000; T0=time.time()
if "--resume" not in sys.argv and BLK.exists(): shutil.rmtree(BLK)
BLK.mkdir(parents=True,exist_ok=True)
env=dict(os.environ); env.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")

def launch(ds):
    lf=open(BLK/f"log_{ds}.txt","w",encoding="utf-8")
    return {"ds":ds,"p":subprocess.Popen([PY,"-I",str(BLOCK),ds],stdout=lf,stderr=subprocess.STDOUT,env=env),"lf":lf,"t0":time.time()}
print("="*96); print(f"SYNTH-MIA ENSEMBLE  (artifact {M.COMMIT[:12]}, no PyPI/tag)  {len(DATASETS)} blocks x {K} parallel"); print("="*96,flush=True)
pending=list(DATASETS); running=[]
while pending or running:
    while pending and len(running)<K:
        ds=pending.pop(0)
        if (BLK/f"done_{ds}.flag").exists(): print(f"  skip {ds}",flush=True); continue
        print(f"  launch {ds}",flush=True); running.append(launch(ds))
    time.sleep(3)
    for r in running[:]:
        rc=r["p"].poll(); el=time.time()-r["t0"]
        if rc is not None:
            r["lf"].close(); ok=(BLK/f"done_{r['ds']}.flag").exists()
            print(f"  {'OK' if ok else 'FAIL'} {r['ds']} rc={rc} ({el/60:.1f}m)",flush=True); running.remove(r)
        elif el>TIMEOUT: r["p"].kill(); r["lf"].close(); print(f"  TIMEOUT {r['ds']}",flush=True); running.remove(r)
print(f"blocks done ({(time.time()-T0)/60:.1f}m)",flush=True)

# -------- aggregate --------
arows=pd.concat([pd.read_csv(f) for f in sorted(BLK.glob("mia_attack_rows_*.csv"))],ignore_index=True)
ens=pd.concat([pd.read_csv(f) for f in sorted(BLK.glob("mia_ens_*.csv"))],ignore_index=True)
nulls=np.concatenate([np.load(f) for f in sorted(BLK.glob("mia_nulls_*.npy"))]) if list(BLK.glob("mia_nulls_*.npy")) else np.array([])
arows.to_csv(OUT/"mia_per_attack_cells.csv",index=False); ens.to_csv(OUT/"mia_ensemble_cells.csv",index=False)
TAU05=float(np.quantile(nulls,0.95)); TAU01=float(np.quantile(nulls,0.99))
FPR05=float(np.mean(nulls>TAU05)); FPR01=float(np.mean(nulls>TAU01))
print(f"\n[ENSEMBLE NULL] draws={nulls.size}  tau.05={TAU05:+.4f} tau.01={TAU01:+.4f}  realized FPR .05={FPR05:.4f} .01={FPR01:.4f}")

# per-attack summary (pooled)
pa=arows.groupby("attack").agg(n=("adv","size"),adv=("adv","mean"),auc=("auc","mean"),
     tpr001=("tpr_at_fpr001","mean"),tpr01=("tpr_at_fpr01","mean"),eps=("eps_hat_lower","mean")).reset_index()
pa=pa.sort_values("adv",ascending=False); pa.to_csv(OUT/"mia_per_attack_summary.csv",index=False)
print("\n[PER-ATTACK pooled]  (adv=mean max TPR-FPR, auc, TPR@FPR, eps_hat_lower)")
print(pa.to_string(index=False))
best_attack=pa.iloc[0]["attack"]; best_eps_attack=pa.sort_values("eps",ascending=False).iloc[0]
print(f"  best single by advantage: {best_attack} (adv {pa.iloc[0]['adv']:+.4f})")
print(f"  best single eps_hat_lower: {best_eps_attack['attack']} = {best_eps_attack['eps']:+.4f}")
print(f"  ENSEMBLE eps_hat_lower (best-attack-per-cell, pooled mean) = {ens.ens_eps_hat_lower.replace([np.inf,-np.inf],np.nan).mean():+.4f}")

# ensemble by (dataset, generator)
g=ens.groupby(["dataset","generator"]).ens_adv.agg(["mean","count"]).reset_index()
g["gt_tau05"]=g["mean"]>TAU05; g["gt_tau01"]=g["mean"]>TAU01; g.to_csv(OUT/"mia_ensemble_by_group.csv",index=False)
n5=int(g.gt_tau05.sum()); n1=int(g.gt_tau01.sum())
m,lo,hi=M_bca=(ens.ens_adv.mean(),*np.percentile(np.random.default_rng(1).choice(ens.ens_adv.to_numpy(),(2000,len(ens))).mean(1),[2.5,97.5]))
print(f"\n[ENSEMBLE by (dataset,generator): {len(g)} groups]  pooled mean ens_adv={m:+.4f} [{lo:+.4f},{hi:+.4f}]")
print(f"  groups > tau.05: {n5}   groups > tau.01: {n1}")
if n1>0: print("  *** FLAG tau.01 EXCEEDED ***\n"+g[g.gt_tau01].to_string(index=False))
elif n5>0: print(g[g.gt_tau05].to_string(index=False))
else: print("  -> ENSEMBLE NULL HOLDS: 0 groups exceed tau.05")

# -------- identity + spike controls (single process) --------
print("\n[IDENTITY control] ensemble advantage on identity releases (synth=members)",flush=True)
inst=M.attack_instances()
import mia_block as MB
idrows=[]
for ds in DATASETS:
    advs=[]; dr=[]
    for seed in [11,22,33]:
        c=M.load_cell_mia(ds,None,None,seed,identity=True)
        if c is None: continue
        sc=MB.attack_scores(inst,c)
        if not sc: continue
        advs.append(max(v[0] for v in sc.values()))
        dr.append(MB.ensemble_null([v[5] for v in sc.values()],c["n"],2000,seed=500+seed))
    if not advs: continue
    pooled=np.concatenate(dr); t05=float(np.quantile(pooled,0.95))
    idrows.append({"dataset":ds,"id_ens_adv":float(np.mean(advs)),"id_tau05":t05,"gate":"PASS" if np.mean(advs)>t05 else "FAIL"})
ID=pd.DataFrame(idrows); ID.to_csv(OUT/"mia_identity.csv",index=False); print(ID.to_string(index=False))
print(f"  identity gate: {(ID.gate=='PASS').sum()}/{len(ID)} PASS",flush=True)

print("\n[SPIKE control] ensemble detection floor (inject members into dp_aim eps3)",flush=True)
SPIKE=["acs_pums","uci_adult"]; FRACS=[0.0,0.005,0.01,0.02,0.05,0.1,0.25]
srows=[]
for ds in SPIKE:
    data={f:[] for f in FRACS}
    for seed in [11,22,33]:
        for f in FRACS:
            c=M.load_cell_mia(ds,"dp_aim",3.0,seed,spike_frac=f)
            if c is None: continue
            sc=MB.attack_scores(inst,c)
            if sc: data[f].append(max(v[0] for v in sc.values()))
    floor=None
    for f in FRACS:
        if f==0: continue
        inc=[data[f][i]-data[0.0][i] for i in range(min(len(data[f]),len(data[0.0])))]
        mm,llo,hhi=M.__dict__.get("bca",None)(inc) if False else (np.mean(inc),np.percentile(np.random.default_rng(2).choice(inc,(2000,len(inc))).mean(1),2.5),0)
        sig=llo>0; srows.append({"dataset":ds,"frac":f,"inc_mean":mm,"inc_lo":llo,"sig":sig})
        if sig and floor is None: floor=f
    srows.append({"dataset":ds,"frac":"FLOOR","inc_mean":floor,"inc_lo":np.nan,"sig":np.nan})
    prog=" ".join(f"{r['frac']}:{r['inc_mean']:+.3f}{'*' if r['sig'] else ''}" for r in srows if r['dataset']==ds and r['frac']!='FLOOR')
    print(f"  {ds}: floor={floor}  [{prog}]",flush=True)
pd.DataFrame(srows).to_csv(OUT/"mia_spike_floor.csv",index=False)

pd.DataFrame([{"instrument":"Synth-MIA-ensemble","artifact_commit":M.COMMIT,"attacks_run":",".join(STABLE),
  "kde_attacks_attempted":"GenLRA,DOMIAS,DensityEstimate","n_cells":int(ens.shape[0]),
  "ens_tau05":TAU05,"ens_tau01":TAU01,"fpr05":FPR05,"fpr01":FPR01,"ens_mean_adv":m,
  "groups_total":len(g),"groups_gt_tau05":n5,"groups_gt_tau01":n1,
  "best_attack":best_attack,"identity_pass":int((ID.gate=='PASS').sum()),
  "runtime_min":round((time.time()-T0)/60,2)}]).to_csv(OUT/"mia_summary.csv",index=False)
print(f"\nVERDICT: ensemble {'CROSSES tau.01 (FLAG)' if n1>0 else ('crosses tau.05 only' if n5>0 else 'does NOT cross tau.05 — NULL HOLDS')} "
      f"at (dataset,generator) grouping. runtime {(time.time()-T0)/60:.1f}m.")
print("wrote mia_per_attack_cells.csv, mia_ensemble_cells.csv, mia_per_attack_summary.csv, mia_ensemble_by_group.csv, mia_identity.csv, mia_spike_floor.csv, mia_summary.csv",flush=True)
