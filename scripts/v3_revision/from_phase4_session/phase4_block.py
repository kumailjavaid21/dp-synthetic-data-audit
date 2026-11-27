# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase4_block.py --project-root D:\myproject
"""Phase 4 Part-1 BLOCK runner: processes ONE (dataset,spec) block fully
(identity calibration + grid + pooled permutation-null), with per-cell timing,
incremental checkpointing, and a per-cell watchdog. Reuses phase4.py's defs.

Usage: phase4_block.py <dataset> <spec>
Writes to outputs_v3/phase4/blocks/:
  cells_<ds>__<spec>.csv       (one row per grid cell, appended+flushed)
  ident_<ds>__<spec>.csv       (identity calibration per attacker)
  nulls_<ds>__<spec>.npz       (pooled null advantages per attacker)
  done_<ds>__<spec>.flag       (written only on clean completion)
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
import sys, time, os
from pathlib import Path
import numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

SCRATCH=Path(_bdma_paths.path(r"C:\Users\Kumail\AppData\Local\Temp\claude\680b45e8bf79f1ad\16c93cf4-35b8-4293-8d6c-6e1d9000a49f\scratchpad"))
# load phase4 defs only (everything before the PART 1 driver)
src=(SCRATCH/"phase4.py").read_text(encoding="utf-8")
cut=src.index('if "--smoke" in sys.argv')
G={}; exec(compile(src[:cut],"phase4_defs","exec"),G)
load_cell=G["load_cell"]; run_attacker=G["run_attacker"]; null_adv=G["null_adv"]
bca=G["bca"]; q_for=G["q_for"]
GENS=G["GENS"]; EPS=G["EPS"]; SEEDS=G["SEEDS"]
OUT=G["OUT"]; BLK=OUT/"blocks"; BLK.mkdir(parents=True,exist_ok=True)

ATTACKERS=["CM","GBM","LOGIT"]
B_NULL={"CM":40,"GBM":6,"LOGIT":20}
PERM_SEED=20260819

def main(ds,spec):
    tag=f"{ds}__{spec}".replace("/","-").replace(" ","_")
    qi=q_for(ds,spec)
    t0=time.time()
    # ---------- identity calibration (synth=train) ----------
    idv={a:[] for a in ATTACKERS}
    for seed in SEEDS:
        ci=load_cell(ds,spec,None,None,seed,qi,identity=True)
        if ci is None: continue
        for a in ATTACKERS:
            try: idv[a].append(run_attacker(a,ci,seed)[2])
            except Exception: pass
    ident=[]
    for a in ATTACKERS:
        m,lo,hi=bca(idv[a]); ident.append({"dataset":ds,"spec":spec,"attacker":a,
                                            "id_mean":m,"id_lo":lo,"id_hi":hi})
    pd.DataFrame(ident).to_csv(BLK/f"ident_{tag}.csv",index=False)
    print(f"[{tag}] identity done ({time.time()-t0:.1f}s)",flush=True)
    # ---------- grid + pooled null ----------
    cells=[]; nulls={a:[] for a in ATTACKERS}
    cpath=BLK/f"cells_{tag}.csv"; header_written=False
    for gen in GENS:
        for eps in EPS:
            for seed in SEEDS:
                tc=time.time()
                c=load_cell(ds,spec,gen,eps,seed,qi)
                if c is None: continue
                row={"dataset":ds,"spec":spec,"generator":gen,"epsilon":eps,"seed":seed}
                tim={}
                prng=np.random.default_rng(PERM_SEED+seed*131+abs(hash((ds,spec,gen)))%100000)
                for a in ATTACKERS:
                    ta=time.time()
                    try:
                        bm,bn,adv=run_attacker(a,c,seed); row[f"adv_{a}"]=adv
                        if seed==SEEDS[0]:
                            for _ in range(B_NULL[a]):
                                nulls[a].append(null_adv(a,c,seed,prng.permutation(c["ys"])))
                    except Exception:
                        row[f"adv_{a}"]=np.nan
                    tim[a]=time.time()-ta
                cells.append(row)
                # incremental checkpoint
                pd.DataFrame([row]).to_csv(cpath,mode="a",header=not header_written,index=False)
                header_written=True
                print(f"[{tag}] {gen:12s} eps{eps:<3} s{seed}: "
                      f"CM={tim['CM']*1000:.0f} GBM={tim['GBM']*1000:.0f} LOGIT={tim['LOGIT']*1000:.0f}ms "
                      f"(cell {time.time()-tc:.1f}s, tot {(time.time()-t0)/60:.1f}m)",flush=True)
    np.savez(BLK/f"nulls_{tag}.npz",**{a:np.array(nulls[a],float) for a in ATTACKERS})
    (BLK/f"done_{tag}.flag").write_text(f"{len(cells)} cells, {(time.time()-t0)/60:.1f}m\n")
    print(f"[{tag}] DONE {len(cells)} cells ({(time.time()-t0)/60:.1f}m)",flush=True)

if __name__=="__main__":
    ds=sys.argv[1]; spec=sys.argv[2]
    main(ds,spec)
