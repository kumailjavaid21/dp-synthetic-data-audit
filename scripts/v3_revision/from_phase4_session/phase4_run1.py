# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase4_run1.py --project-root D:\myproject
"""Phase 4 Part-1 ORCHESTRATOR. Runs each (dataset,spec) block as its own fresh
subprocess (fixes the state-accumulation hang of the single long-lived process),
up to K in parallel with capped threads, each with a hard wall-time timeout and
resume-via-done-flag. Then aggregates block checkpoints into the Part-1 deliverables.

Writes outputs_v3/phase4/: part1_cells.csv, part1_attacker_summary.csv,
part1_identity_{CM,GBM,LOGIT}.csv, _tau.npy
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
import sys, time, os, subprocess, shutil
from pathlib import Path
import numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

SCRATCH=Path(_bdma_paths.path(r"C:\Users\Kumail\AppData\Local\Temp\claude\680b45e8bf79f1ad\16c93cf4-35b8-4293-8d6c-6e1d9000a49f\scratchpad"))
PY=_bdma_paths.path(r"D:\myproject\venv_scratch_6i1\Scripts\python.exe")
BLOCK=SCRATCH/"phase4_block.py"
src=(SCRATCH/"phase4.py").read_text(encoding="utf-8")
cut=src.index('if "--smoke" in sys.argv')
G={}; exec(compile(src[:cut],"phase4_defs","exec"),G)
SENS=G["SENS"]; bca=G["bca"]; OUT=G["OUT"]; BLK=OUT/"blocks"
ATTACKERS=["CM","GBM","LOGIT"]
K_PARALLEL=4
TIMEOUT=900          # seconds per block (healthy block ~3-6 min)
FRESH=("--resume" not in sys.argv)

def tag_of(ds,spec): return f"{ds}__{spec}".replace("/","-").replace(" ","_")
blocks=[(ds,spec) for ds in SENS for spec in SENS[ds]]

if FRESH and BLK.exists(): shutil.rmtree(BLK)
BLK.mkdir(parents=True,exist_ok=True)

env=dict(os.environ); env.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                                 OPENBLAS_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2")

def launch(ds,spec):
    lp=BLK/f"log_{tag_of(ds,spec)}.txt"; lf=open(lp,"w",encoding="utf-8")
    p=subprocess.Popen([PY,"-I",str(BLOCK),ds,spec],stdout=lf,stderr=subprocess.STDOUT,env=env)
    return {"ds":ds,"spec":spec,"p":p,"lf":lf,"t0":time.time()}

print("="*90); print(f"PHASE 4 PART 1 orchestrator: {len(blocks)} blocks, {K_PARALLEL} parallel, timeout {TIMEOUT}s/block")
print("="*90,flush=True)
pending=list(blocks); running=[]; results={}
T0=time.time()
while pending or running:
    while pending and len(running)<K_PARALLEL:
        ds,spec=pending.pop(0)
        if (BLK/f"done_{tag_of(ds,spec)}.flag").exists():
            print(f"  skip (done): {ds}/{spec}",flush=True); results[(ds,spec)]="done"; continue
        print(f"  launch: {ds}/{spec}",flush=True); running.append(launch(ds,spec))
    time.sleep(2)
    for r in running[:]:
        rc=r["p"].poll(); el=time.time()-r["t0"]
        if rc is not None:
            r["lf"].close()
            ok=(BLK/f"done_{tag_of(r['ds'],r['spec'])}.flag").exists()
            print(f"  {'OK  ' if ok else 'FAIL'}: {r['ds']}/{r['spec']} rc={rc} ({el/60:.1f}m)",flush=True)
            results[(r["ds"],r["spec"])]="done" if ok else f"rc{rc}"; running.remove(r)
        elif el>TIMEOUT:
            r["p"].kill(); r["lf"].close()
            print(f"  TIMEOUT kill: {r['ds']}/{r['spec']} ({el/60:.1f}m)",flush=True)
            results[(r["ds"],r["spec"])]="timeout"; running.remove(r)
print(f"\nall blocks finished ({(time.time()-T0)/60:.1f}m). statuses: "
      f"{sum(v=='done' for v in results.values())}/{len(blocks)} done",flush=True)

# ---------------- aggregate ----------------
cell_files=sorted(BLK.glob("cells_*.csv"))
res=pd.concat([pd.read_csv(f) for f in cell_files],ignore_index=True) if cell_files else pd.DataFrame()
res.to_csv(OUT/"part1_cells.csv",index=False)
idents=pd.concat([pd.read_csv(f) for f in sorted(BLK.glob("ident_*.csv"))],ignore_index=True)
nulls={a:[] for a in ATTACKERS}
for f in sorted(BLK.glob("nulls_*.npz")):
    z=np.load(f)
    for a in ATTACKERS:
        if a in z: nulls[a].append(z[a])
nulls={a:(np.concatenate(v) if v else np.array([])) for a,v in nulls.items()}
tau={a:(float(np.quantile(nulls[a],0.95)),float(np.quantile(nulls[a],0.99)),int(nulls[a].size))
     for a in ATTACKERS}
np.save(OUT/"_tau.npy",tau,allow_pickle=True)

rows=[]
for a in ATTACKERS:
    s=res[f"adv_{a}"].dropna() if f"adv_{a}" in res else pd.Series([],dtype=float)
    m,lo,hi=bca(s.to_numpy()); t05,t01,nn=tau[a]
    g=res.groupby(["dataset","spec"])[f"adv_{a}"].mean()
    ida=idents[idents.attacker==a]
    rows.append({"attacker":a,"identity_mean_adv":float(ida.id_mean.mean()),
                 "tau05":t05,"tau01":t01,"null_n":nn,"grid_mean_adv":m,"bca_lo":lo,"bca_hi":hi,
                 "n_configs":int(g.size),"configs>tau05":int((g>t05).sum()),
                 "configs>tau01":int((g>t01).sum())})
    # per-attacker identity table (one row per dataset,spec)
    ida.to_csv(OUT/f"part1_identity_{a}.csv",index=False)
P1=pd.DataFrame(rows); P1.to_csv(OUT/"part1_attacker_summary.csv",index=False)

print("\nPER-ATTACKER SUMMARY:")
print(f"{'attacker':7s} {'id_adv':>7s} {'tau05':>7s} {'tau01':>7s} {'grid_mean':>10s} {'BCa95':>20s} {'>t05':>5s} {'>t01':>5s} {'nulls':>6s}")
for _,r in P1.iterrows():
    print(f"{r.attacker:7s} {r.identity_mean_adv:>+7.3f} {r.tau05:>+7.3f} {r.tau01:>+7.3f} "
          f"{r.grid_mean_adv:>+10.4f} [{r.bca_lo:+.4f},{r.bca_hi:+.4f}] "
          f"{int(r['configs>tau05']):>5d} {int(r['configs>tau01']):>5d} {int(r.null_n):>6d}")
print(f"  n_configs per attacker = {int(P1.n_configs.iloc[0])}; grid cells = {len(res)}")
print("\nPART 1 complete. wrote part1_cells.csv, part1_attacker_summary.csv, part1_identity_*.csv, _tau.npy to",OUT,flush=True)
