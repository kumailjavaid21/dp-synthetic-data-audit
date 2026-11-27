# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_block.py --project-root D:\myproject
"""Synth-MIA block runner: one dataset, all gen x eps x seed cells.
Runs 7 stable attacks (+ 3 KDE density attacks attempted, contribute where numerically
feasible). Per cell: per-attack advantage/AUC/TPR@FPR/eps_hat_lower + ensemble advantage
(max over succeeding attacks). Membership-permutation ensemble null on seed[0] cells
(fast KS under relabeling, shared permutation across attacks). Writes checkpoints.
Usage: mia_block.py <dataset>"""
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
sys.path.insert(0,_bdma_paths.path(r"C:/Users/Kumail/AppData/Local/Temp/claude/680b45e8bf79f1ad/16c93cf4-35b8-4293-8d6c-6e1d9000a49f/scratchpad"))
import mia_lib as M
sys.path.insert(0,_bdma_paths.path(r"D:/myproject/scripts"))
from compute_eps_hat import eps_hat_from_scores
OUT=Path(_bdma_paths.path(r"D:/myproject"))/"outputs_v3"/"phase4"; BLK=OUT/"mia_blocks"; BLK.mkdir(parents=True,exist_ok=True)
STABLE=["DCR","DCRDiff","LOGAN","DPI","MC","Classifier","LocalNeighborhood"]
KDE=["GenLRA","DOMIAS","DensityEstimate"]
ALL=STABLE+KDE
GENS=M.ATK and ["dp_aim","mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"]
EPS=[0.5,1.0,2.0,3.0,5.0]; SEEDS=[11,22,33,44,55]; B_NULL=2000

def attack_scores(inst,c):
    """Return dict attack-> (adv,auc,tpr001,tpr01,eps_lower,scores) for succeeding attacks."""
    out={}
    for nm in ALL:
        a=inst.get(nm)
        if isinstance(a,tuple) or a is None: continue
        try:
            y,sc=a.attack(c["mem"],c["non"],c["synth"],c["ref"])
            sc=np.asarray(sc,float)
            if not np.all(np.isfinite(sc)):
                fin=sc[np.isfinite(sc)]; hi=(fin.max()+1) if fin.size else 1.0; lo=(fin.min()-1) if fin.size else -1.0
                sc=np.where(np.isposinf(sc),hi,np.where(np.isneginf(sc),lo,np.nan_to_num(sc)))
            adv,auc,fpr,tpr=M.mia_advantage(y,sc)
            e=eps_hat_from_scores(sc,y).get("eps_hat_lower",np.nan)
            out[nm]=(adv,auc,M.tpr_at_fpr(fpr,tpr,0.001),M.tpr_at_fpr(fpr,tpr,0.01),e,sc)
        except Exception:
            continue
    return out

def ensemble_null(score_list,n,B,seed):
    rng=np.random.default_rng(seed); twon=2*n; k=np.arange(1,twon+1); orders=[np.argsort(-s) for s in score_list]
    out=np.empty(B); CH=250
    for b0 in range(0,B,CH):
        bb=min(CH,B-b0); Mm=np.zeros((bb,twon))
        for i in range(bb): Mm[i,rng.permutation(twon)[:n]]=1.0
        best=np.full(bb,-np.inf)
        for order in orders:
            a=((2*np.cumsum(Mm[:,order],axis=1)-k)/n).max(axis=1); best=np.maximum(best,a)
        out[b0:b0+bb]=best
    return out

def main(ds):
    inst=M.attack_instances(); tag=ds
    arows=[]; erows=[]; nulls=[]; t0=time.time(); nc=0
    apath=BLK/f"mia_attack_rows_{tag}.csv"; epath=BLK/f"mia_ens_{tag}.csv"; hdr=False
    for gen in GENS:
        for eps in EPS:
            for seed in SEEDS:
                c=M.load_cell_mia(ds,gen,eps,seed)
                if c is None: continue
                sc=attack_scores(inst,c); n=c["n"]
                if not sc: continue
                for nm,(adv,auc,t001,t01,e,_s) in sc.items():
                    arows.append({"dataset":ds,"generator":gen,"epsilon":eps,"seed":seed,"attack":nm,
                                  "adv":adv,"auc":auc,"tpr_at_fpr001":t001,"tpr_at_fpr01":t01,"eps_hat_lower":e})
                ens=max(v[0] for v in sc.values())
                best_attack=max(sc.items(),key=lambda kv:kv[1][0])[0]
                best_eps=max((v[4] for v in sc.values() if np.isfinite(v[4])),default=np.nan)
                erows.append({"dataset":ds,"generator":gen,"epsilon":eps,"seed":seed,"ens_adv":ens,
                              "n_attacks":len(sc),"best_attack":best_attack,"ens_eps_hat_lower":best_eps})
                if seed==SEEDS[0]:
                    nulls.append(ensemble_null([v[5] for v in sc.values()],n,B_NULL,seed=9000+hash((ds,gen))%9999))
                nc+=1
                pd.DataFrame(arows[-len(sc):]).to_csv(apath,mode="a",header=not hdr,index=False)
                pd.DataFrame([erows[-1]]).to_csv(epath,mode="a",header=not hdr,index=False); hdr=True
                print(f"[{tag}] {gen:12s} eps{eps:<3} s{seed}: ens_adv={ens:+.3f} best={best_attack} natk={len(sc)} ({(time.time()-t0)/60:.1f}m)",flush=True)
    if nulls: np.save(BLK/f"mia_nulls_{tag}.npy",np.concatenate(nulls))
    (BLK/f"done_{tag}.flag").write_text(f"{nc} cells {(time.time()-t0)/60:.1f}m\n")
    print(f"[{tag}] DONE {nc} cells ({(time.time()-t0)/60:.1f}m)",flush=True)

if __name__=="__main__": main(sys.argv[1])
