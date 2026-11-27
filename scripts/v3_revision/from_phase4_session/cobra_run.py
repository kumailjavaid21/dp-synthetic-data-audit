# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/cobra_run.py --project-root D:\myproject
"""Full CoBP-RA instrument run against cached DP releases (Phase-4 cohort).
Identity gate -> grid -> pooled membership-permutation null -> per-record tail ->
spike power curve. Writes outputs_v3/phase4/cobra_*.csv. No generator retrain."""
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
import cobra_lib as C
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
OUT=Path(_bdma_paths.path(r"D:\myproject"))/"outputs_v3"/"phase4"
SENS=C.SENS; GENS=C.GENS; EPS=C.EPS; SEEDS=C.SEEDS
configs=[(ds,sp) for ds in SENS for sp in SENS[ds]]
B_NULL=2000; T0=time.time()

print("="*96); print(f"CoBP-RA INSTRUMENT  (artifact {C.COMMIT[:12]}, Zenodo {C.ZENODO})"); print("="*96,flush=True)

# ---------------- IDENTITY POSITIVE CONTROL (gate) ----------------
print("\n[1] IDENTITY positive control",flush=True)
id_rows=[]; id_nulls={}
for ds,sp in configs:
    advs=[]; dr=[]
    for seed in SEEDS:
        r=C.run_cell(ds,sp,None,None,seed,identity=True)
        if r is None: continue
        advs.append(r["adv"]); dr.append(C.membership_null(r,B=B_NULL,seed=1000+seed))
    if not advs: id_rows.append({"dataset":ds,"target":sp,"id_adv":np.nan,"id_tau05":np.nan,"gate":"NO_CELL"}); continue
    pooled=np.concatenate(dr); t05=float(np.quantile(pooled,0.95)); t01=float(np.quantile(pooled,0.99))
    a=float(np.mean(advs)); id_rows.append({"dataset":ds,"target":sp,"id_adv":a,"id_tau05":t05,"id_tau01":t01,
                                            "gate":"PASS" if a>t05 else "FAIL"})
ID=pd.DataFrame(id_rows); ID.to_csv(OUT/"cobra_identity.csv",index=False)
npass=int((ID.gate=="PASS").sum()); nfail=int((ID.gate=="FAIL").sum())
print(ID.to_string(index=False))
print(f"  identity gate: {npass}/{len(ID)} PASS, {nfail} FAIL",flush=True)
if npass==0:
    print("\n*** PORT FAILS IDENTITY GATE on all configs -> STOP per brief. ***"); sys.exit(0)

# ---------------- GRID + pooled membership null ----------------
print("\n[2] GRID + membership-permutation null",flush=True)
rows=[]; nulls=[]; perrec_a=[]; perrec_null=[]; nc=0
for ds,sp in configs:
    for gen in GENS:
        for eps in EPS:
            for seed in SEEDS:
                r=C.run_cell(ds,sp,gen,eps,seed)
                if r is None: continue
                rows.append({"dataset":ds,"generator":gen,"target":sp,"epsilon":eps,"seed":seed,
                             "adv":r["adv"],"n_mem":r["n_mem"]})
                nc+=1
                if seed==SEEDS[0]:
                    nulls.append(C.membership_null(r,B=B_NULL,seed=7000+hash((ds,sp,gen))%9999))
                    # per-record tail: a_i = correct(member i) - mean(class-matched non correct)
                    cm,cn,Sm,Sn=r["cm"],r["cn"],r["Sm"],r["Sn"]
                    nonmean={cl:cn[Sn==cl].mean() for cl in np.unique(Sn)}
                    base=np.array([nonmean.get(s,cn.mean()) for s in Sm])
                    perrec_a.append(cm-base)
                    pr=np.random.default_rng(13+hash((ds,sp,gen))%9999)
                    pooledc=np.concatenate([cm,cn]); pooledS=np.concatenate([Sm,Sn]); nm=len(cm)
                    permidx=pr.permutation(len(pooledc)); pcm=pooledc[permidx[:nm]]; pSm=pooledS[permidx[:nm]]
                    pcn=pooledc[permidx[nm:]]; pSn=pooledS[permidx[nm:]]
                    nmn={cl:pcn[pSn==cl].mean() for cl in np.unique(pSn)}
                    perrec_null.append(pcm-np.array([nmn.get(s,pcn.mean()) for s in pSm]))
                if nc%120==0: print(f"  grid {nc} cells ({(time.time()-T0)/60:.1f}m)",flush=True)
res=pd.DataFrame(rows); res.to_csv(OUT/"cobra_grid_cells.csv",index=False)
pooled=np.concatenate(nulls); TAU05=float(np.quantile(pooled,0.95)); TAU01=float(np.quantile(pooled,0.99))
FPR05=float(np.mean(pooled>TAU05)); FPR01=float(np.mean(pooled>TAU01))
print(f"  grid cells={nc}  null_draws={pooled.size}",flush=True)
print(f"  GLOBAL membership tau.05={TAU05:+.4f}  tau.01={TAU01:+.4f}  realized FPR .05={FPR05:.4f} .01={FPR01:.4f}")

# ---------------- decisive grouping (dataset, generator, target) ----------------
g=res.groupby(["dataset","generator","target"]).adv.agg(["mean","count"]).reset_index()
g["exceeds_tau05"]=g["mean"]>TAU05; g["exceeds_tau01"]=g["mean"]>TAU01
g.to_csv(OUT/"cobra_by_group.csv",index=False)
m,lo,hi=C.bca(res.adv.to_numpy())
n5=int(g.exceeds_tau05.sum()); n1=int(g.exceeds_tau01.sum())
print(f"\n[3] DECISIVE GROUPING (dataset,generator,target): {len(g)} groups")
print(f"  pooled grid mean adv = {m:+.4f}  BCa95 [{lo:+.4f},{hi:+.4f}]")
print(f"  groups > tau.05: {n5}   groups > tau.01: {n1}")
if n1>0:
    print("  *** FLAG: groups exceeding tau.01 (headline-relevant) ***")
    print(g[g.exceeds_tau01].to_string(index=False))
elif n5>0:
    print("  groups > tau.05 (below tau.01):")
    print(g[g.exceeds_tau05].to_string(index=False))
else:
    print("  -> NULL HOLDS: 0 groups exceed tau.05.")

# ---------------- per-record upper tail ----------------
A=np.concatenate(perrec_a); AN=np.concatenate(perrec_null)
pt05=float(np.quantile(AN,0.95)); pt01=float(np.quantile(AN,0.99))
tailrow={"n_records":int(A.size),"p95":float(np.quantile(A,0.95)),"p99":float(np.quantile(A,0.99)),
         "max":float(A.max()),"null_tau05":pt05,"null_tau01":pt01,
         "frac>tau05":float(np.mean(A>pt05)),"frac>tau01":float(np.mean(A>pt01))}
pd.DataFrame([tailrow]).to_csv(OUT/"cobra_per_record_tail.csv",index=False)
print(f"\n[4] PER-RECORD UPPER TAIL (n={A.size}): p95={tailrow['p95']:+.3f} p99={tailrow['p99']:+.3f} "
      f"max={tailrow['max']:+.3f} | null t05={pt05:+.3f} t01={pt01:+.3f} | frac>t05={tailrow['frac>tau05']:.4f} frac>t01={tailrow['frac>tau01']:.4f}")

# ---------------- spike power curve ----------------
print("\n[5] SPIKE power curve (partial-record, base dp_aim eps3)",flush=True)
SPIKE=[("acs_pums","DIS"),("uci_adult","marital-status")]; FRACS=[0.0,0.005,0.01,0.02,0.05,0.1,0.25]
def spiked_adv(ds,sp,seed,frac):
    out=C.load_cell_df(ds,sp,"dp_aim",3.0,seed)
    if out is None: return None
    synth_df,mem_df,non_df,qi_cols,target=out
    rng=np.random.default_rng(seed*7+13); N=min(C.CAP,len(synth_df),len(mem_df))
    nleak=int(round(frac*N)); nbase=N-nleak
    base=synth_df.iloc[rng.choice(len(synth_df),min(nbase,len(synth_df)),replace=len(synth_df)<nbase)]
    parts=[base]
    if nleak>0: parts.append(mem_df.iloc[rng.choice(len(mem_df),nleak,replace=len(mem_df)<nleak)][qi_cols+[target]])
    spk=pd.concat(parts).reset_index(drop=True)
    if spk[target].nunique()<2: return None
    non_m=C.class_conditional_non(mem_df,non_df,target,rng)
    cm=C.cobra_correct(spk,mem_df,qi_cols,target); cn=C.cobra_correct(spk,non_m,qi_cols,target)
    ref=pd.concat([mem_df[target],non_m[target]]).value_counts().to_dict()
    wm=C.rarity_weights(mem_df[target].values,ref); wn=C.rarity_weights(non_m[target].values,ref)
    return C.weighted_score(cm,wm)-C.weighted_score(cn,wn)
srows=[]
for ds,sp in SPIKE:
    data={f:[] for f in FRACS}
    for seed in SEEDS:
        for f in FRACS:
            a=spiked_adv(ds,sp,seed,f)
            if a is not None: data[f].append(a)
    floor=None
    for f in FRACS:
        if f==0: continue
        inc=[data[f][i]-data[0.0][i] for i in range(min(len(data[f]),len(data[0.0])))]
        mm,llo,hhi=C.bca(inc); sig=llo>0
        srows.append({"dataset":ds,"target":sp,"frac":f,"inc_mean":mm,"inc_lo":llo,"inc_hi":hhi,"sig":sig})
        if sig and floor is None: floor=f
    srows.append({"dataset":ds,"target":sp,"frac":"FLOOR","inc_mean":floor,"inc_lo":np.nan,"inc_hi":np.nan,"sig":np.nan})
    prog=" ".join(f"{r['frac']}:{r['inc_mean']:+.3f}{'*' if r['sig'] else ''}" for r in srows if r['dataset']==ds and r['frac']!='FLOOR')
    print(f"  {ds}/{sp}: floor={floor}   [{prog}]",flush=True)
pd.DataFrame(srows).to_csv(OUT/"cobra_spike_floor.csv",index=False)

# ---------------- summary ----------------
pd.DataFrame([{"instrument":"CoBP-RA","artifact_commit":C.COMMIT,"zenodo":C.ZENODO,
               "n_grid_cells":nc,"grid_mean_adv":m,"bca_lo":lo,"bca_hi":hi,
               "tau05":TAU05,"tau01":TAU01,"fpr05":FPR05,"fpr01":FPR01,
               "groups_total":len(g),"groups_gt_tau05":n5,"groups_gt_tau01":n1,
               "identity_pass":npass,"identity_fail":nfail,
               "runtime_min":round((time.time()-T0)/60,2)}]).to_csv(OUT/"cobra_summary.csv",index=False)
print(f"\nDONE in {(time.time()-T0)/60:.1f}m. FLAG={'YES tau.01 exceeded' if n1>0 else 'none'}.")
print("wrote cobra_identity.csv, cobra_grid_cells.csv, cobra_by_group.csv, cobra_per_record_tail.csv, cobra_spike_floor.csv, cobra_summary.csv",flush=True)
