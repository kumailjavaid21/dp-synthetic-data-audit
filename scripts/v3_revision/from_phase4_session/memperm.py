# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/memperm.py --project-root D:\myproject
"""Membership-indicator permutation null for BOTH instruments.

For each cell we hold every record's (Q, S) and the attacker's prediction FIXED
(predictions depend only on the record's features + the cached synth-trained
attacker; no generator is retrained), then permute which records are labelled
member vs non-member and recompute the member-minus-non balanced-accuracy
advantage. tau = (1-alpha) quantile of the pooled permutation advantages.

Instrument 1 (memorization): synth-trained brute 1-NN over full X (analysis_10e).
Instrument 2 (attribute-only): conditional-mode Q->S (phase4 public-schema CM).

Reuses cached synth only. Writes outputs_v3/phase4/memperm_*.csv.
Run with --smoke to validate observed advantages against the panel on a few cells.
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
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject")); OUT=REPO/"outputs_v3"/"phase4"
sys.path.insert(0,str(REPO/"scripts"))
import analysis_10e as AE          # memorization 1-NN harness (cached synth)
SCRATCH=Path(_bdma_paths.path(r"C:\Users\Kumail\AppData\Local\Temp\claude\680b45e8bf79f1ad\16c93cf4-35b8-4293-8d6c-6e1d9000a49f\scratchpad"))
src=(SCRATCH/"phase4.py").read_text(encoding="utf-8"); cut=src.index('if "--smoke" in sys.argv')
P4={}; exec(compile(src[:cut],"phase4_defs","exec"),P4)   # phase4 CM attacker

B_PERM=400; PERM_SEED=20260820
SMOKE="--smoke" in sys.argv
AGE_EDGES=[25,35,45,55,65]
AGE_ATTR={("acs_pums","AGEP"),("uci_bank_marketing","age"),("uci_heart_disease","age")}
def _band(col): return np.digitize(pd.to_numeric(pd.Series(col),errors="coerce").to_numpy(float),AGE_EDGES,right=False)

def balacc_idx(S,correct,idx):
    s=S[idx]; c=correct[idx]; tot=0.0; cnt=0
    for cl in np.unique(s):
        m=(s==cl); t=int(m.sum())
        if t>0: tot+=c[m].sum()/t; cnt+=1
    return tot/cnt if cnt else np.nan

def memperm_draws(Sm,Pm,Sn,Pn,B,rng):
    """Return (observed_adv, array of B permutation advantages)."""
    S=np.concatenate([Sm,Sn]); P=np.concatenate([Pm,Pn])
    correct=(P==S).astype(np.float64); n=len(S); nm=len(Sm)
    obs=balacc_idx(S,correct,np.arange(nm))-balacc_idx(S,correct,np.arange(nm,n))
    classes=np.unique(S)
    masks=[(S==cl).astype(np.float64) for cl in classes]
    corr=[((correct>0)&(S==cl)).astype(np.float64) for cl in classes]
    draws=np.empty(B); CH=200
    for b0 in range(0,B,CH):
        bb=min(CH,B-b0); Rr=rng.random((bb,n)); order=np.argsort(Rr,axis=1)
        memb=np.zeros((bb,n)); rows=np.arange(bb)[:,None]; memb[rows,order[:,:nm]]=1.0
        nonb=1.0-memb
        msum=np.zeros(bb); mcnt=np.zeros(bb); nsum=np.zeros(bb); ncnt=np.zeros(bb)
        for mk,ck in zip(masks,corr):
            tm=memb@mk; cm=memb@ck; tn=nonb@mk; cn=nonb@ck
            with np.errstate(invalid="ignore",divide="ignore"):
                rm=np.where(tm>0,cm/tm,np.nan); rn=np.where(tn>0,cn/tn,np.nan)
            vm=~np.isnan(rm); vn=~np.isnan(rn)
            msum+=np.where(vm,rm,0.0); mcnt+=vm; nsum+=np.where(vn,rn,0.0); ncnt+=vn
        draws[b0:b0+bb]=(msum/np.where(mcnt>0,mcnt,np.nan))-(nsum/np.where(ncnt>0,ncnt,np.nan))
    return obs,draws

# ------------------------------------------------------------------ INSTRUMENT 1
def mem_cell_preds(ds,gen,eps,seed,attr):
    """Recompute per-record 1-NN preds on members & non-members (cached synth)."""
    synth=AE.load_synth(REPO/"outputs_v2"/"grid",ds,gen,eps,seed)
    if synth is None: return None
    tr,te=AE.load_splits(ds,seed)
    lt=AE._resolve_attr(tr,attr); ln=AE._resolve_attr(te,attr); ls=AE._resolve_attr(synth,attr)
    if lt is None or ln is None or ls is None: return None
    y_mem,drop=lt; y_non,_=ln; y_syn,_=ls
    if (ds,attr) in AGE_ATTR:   # public band-encoding (matches the phase-2 panel)
        y_mem=_band(tr[attr]); y_non=_band(te[attr]); y_syn=_band(synth[attr])
    if len(np.unique(y_syn))<2: return None
    feat=[c for c in tr.columns if c not in drop and c in te.columns and c in synth.columns
          and str(c).lower() not in {"target","target_bin","label","y"}]
    Xm=tr[feat].astype(np.float32).to_numpy(); Xn=te[feat].astype(np.float32).to_numpy()
    Xs=synth[feat].astype(np.float32).to_numpy()
    CAP=5000; rng=np.random.default_rng(seed)
    if Xm.shape[0]>CAP: i=rng.choice(Xm.shape[0],CAP,replace=False); Xm=Xm[i]; y_mem=y_mem[i]
    if Xn.shape[0]>CAP: i=rng.choice(Xn.shape[0],CAP,replace=False); Xn=Xn[i]; y_non=y_non[i]
    if Xs.shape[0]>CAP: i=rng.choice(Xs.shape[0],CAP,replace=False); Xs=Xs[i]; y_syn=y_syn[i]
    pm=AE._brute_1nn_predict(Xs,y_syn,Xm); pn=AE._brute_1nn_predict(Xs,y_syn,Xn)
    return y_mem,pm,y_non,pn

# ------------------------------------------------------------------ INSTRUMENT 2
def attr_cell_preds(ds,spec,gen,eps,seed):
    c=P4["load_cell"](ds,spec,gen,eps,seed,P4["q_for"](ds,spec))
    if c is None: return None
    pm,pn=P4["cm_fit_predict"](c["prof_s"],c["ys"],c["prof_m"],c["prof_n"],c["lv"],c["pv"])
    return c["ym"],pm,c["yn"],pn

def run_instrument(name,cells_iter,rng):
    pooled=[]; perds={}; obs_rows=[]; t0=time.time(); nc=0
    for (ds,gen,eps,seed,attr),preds in cells_iter:
        if preds is None: continue
        Sm,Pm,Sn,Pn=preds
        if len(np.unique(Sm))<2 and len(np.unique(Sn))<2: continue
        obs,draws=memperm_draws(Sm,Pm,Sn,Pn,B_PERM,rng)
        pooled.append(draws); perds.setdefault(ds,[]).append(draws)
        obs_rows.append({"dataset":ds,"generator":gen,"epsilon":eps,"seed":seed,"attr":attr,"adv_obs":obs})
        nc+=1
        if nc%200==0: print(f"  [{name}] {nc} cells ({(time.time()-t0)/60:.1f}m)",flush=True)
    pooled=np.concatenate(pooled) if pooled else np.array([])
    tau05=float(np.quantile(pooled,0.95)); tau01=float(np.quantile(pooled,0.99))
    fpr05=float(np.mean(pooled>tau05)); fpr01=float(np.mean(pooled>tau01))
    perds_tau={ds:(float(np.quantile(np.concatenate(v),0.95)),
                   float(np.quantile(np.concatenate(v),0.99)),int(np.concatenate(v).size))
               for ds,v in perds.items()}
    return dict(name=name,n_cells=nc,n_draws=int(pooled.size),tau05=tau05,tau01=tau01,
                fpr05=fpr05,fpr01=fpr01,perds=perds_tau,obs=pd.DataFrame(obs_rows))

# ------------------------------------------------------------------ cell lists
panel=pd.read_csv(OUT.parent/"phase2"/"A_full_measured_panel.csv")
panel=panel[~panel.is_degenerate.astype(bool)]
mem_cells=[(r.dataset,r.generator,float(r.epsilon),int(r.seed),r.sensitive_attr) for r in panel.itertuples()]

SENS=P4["SENS"]; GENS=P4["GENS"]; EPS=P4["EPS"]; SEEDS=P4["SEEDS"]
attr_cells=[(ds,gen,eps,seed,sp) for ds in SENS for sp in SENS[ds]
            for gen in GENS for eps in EPS for seed in SEEDS]

if SMOKE:
    print("SMOKE: memorization vs panel")
    for (ds,gen,eps,seed,attr) in mem_cells[:4]:
        pr=mem_cell_preds(ds,gen,eps,seed,attr)
        if pr is None: print("  None",ds,gen,eps,seed,attr); continue
        obs,_=memperm_draws(*pr,50,np.random.default_rng(1))
        pv=panel[(panel.dataset==ds)&(panel.generator==gen)&(panel.epsilon==eps)&(panel.seed==seed)&(panel.sensitive_attr==attr)].aia_advantage.iloc[0]
        print(f"  {ds}/{gen}/{attr} e{eps} s{seed}: recomputed_obs={obs:+.4f}  panel_adv={pv:+.4f}  match={abs(obs-pv)<1e-6}")
    print("SMOKE: attribute-only CM (2 cells)")
    for (ds,gen,eps,seed,sp) in [("acs_pums","dp_aim",1.0,11,"DIS"),("uci_adult","mst",2.0,22,"sex")]:
        pr=attr_cell_preds(ds,sp,gen,eps,seed)
        if pr is None: print("  None",ds,sp,gen); continue
        obs,dr=memperm_draws(*pr,200,np.random.default_rng(1))
        print(f"  {ds}/{sp}/{gen}: obs={obs:+.4f}  null_tau05={np.quantile(dr,0.95):+.4f}")
    sys.exit(0)

rng=np.random.default_rng(PERM_SEED)
print("="*96); print("MEMBERSHIP-INDICATOR PERMUTATION NULL"); print("="*96,flush=True)
print(f"INSTRUMENT 1: memorization 1-NN  ({len(mem_cells)} panel cells)",flush=True)
R1=run_instrument("mem",((c,mem_cell_preds(*c)) for c in mem_cells),rng)
print(f"INSTRUMENT 2: attribute-only CM  ({len(attr_cells)} planned cells)",flush=True)
R2=run_instrument("attr",((c,attr_cell_preds(c[0],c[4],c[1],c[2],c[3])) for c in attr_cells),rng)

CUR={"mem":{"g05":0.052,"g01":None,"perds":None},"attr":{"g05":0.0115,"g01":None}}
# load current per-dataset label-perm taus
cur_mem=pd.read_csv(OUT.parent/"phase2b"/"A_tau_per_dataset.csv").set_index("dataset")
cur_attr=pd.read_csv(OUT.parent/"phase2c"/"C_tau_per_dataset.csv").set_index("dataset")

def report(R,cur_perds,cur_g05,label):
    print("\n"+"="*96); print(f"{label}  [MEMBERSHIP-perm null]"); print("="*96)
    print(f"  cells={R['n_cells']}  pooled_draws={R['n_draws']}")
    print(f"  GLOBAL tau.05 = {R['tau05']:+.4f}   (current label-perm tau.05 = {cur_g05})   delta={R['tau05']-cur_g05:+.4f}")
    print(f"  GLOBAL tau.01 = {R['tau01']:+.4f}")
    print(f"  realized FPR: @tau.05={R['fpr05']:.4f}  @tau.01={R['fpr01']:.4f}")
    print(f"  {'dataset':20s} {'memb_tau.05':>11s} {'cur_tau.05':>11s} {'delta':>8s} {'move>.005':>9s}")
    rows=[]
    for ds in sorted(R["perds"]):
        mt=R["perds"][ds][0]
        ct=float(cur_perds.loc[ds,"tau05"]) if ds in cur_perds.index else np.nan
        d=mt-ct; flag="FLAG" if abs(d)>0.005 else ""
        print(f"  {ds:20s} {mt:>+11.4f} {ct:>+11.4f} {d:>+8.4f} {flag:>9s}")
        rows.append({"dataset":ds,"memb_tau05":mt,"memb_tau01":R["perds"][ds][1],"cur_label_tau05":ct,"delta":d,"flag_move":flag})
    # config-level: does null still hold?
    cfg=R["obs"].groupby(["dataset","generator","attr"]).adv_obs.mean().reset_index()
    cfg["memb_tau05_ds"]=cfg.dataset.map(lambda d: R["perds"].get(d,(np.nan,))[0])
    cfg["exceeds_global05"]=cfg.adv_obs>R["tau05"]
    cfg["exceeds_global01"]=cfg.adv_obs>R["tau01"]
    cfg["exceeds_ds05"]=cfg.adv_obs>cfg.memb_tau05_ds
    ng5=int(cfg.exceeds_global05.sum()); ng1=int(cfg.exceeds_global01.sum()); nd5=int(cfg.exceeds_ds05.sum())
    print(f"\n  configs (dataset,generator,attr) = {len(cfg)}")
    print(f"  exceed GLOBAL tau.05: {ng5}   GLOBAL tau.01: {ng1}   per-dataset tau.05: {nd5}")
    if ng5 or nd5:
        print("  CROSSINGS:")
        for _,r in cfg[cfg.exceeds_global05|cfg.exceeds_ds05].iterrows():
            print(f"    {r.dataset}/{r.generator}/{r.attr}: adv={r.adv_obs:+.4f} (gl05 {R['tau05']:+.4f}, ds05 {r.memb_tau05_ds:+.4f})")
    else:
        print("  -> NULL HOLDS: 0 configs exceed the membership-permutation tau.")
    pd.DataFrame(rows).to_csv(OUT/f"memperm_{R['name']}_perdataset.csv",index=False)
    cfg.to_csv(OUT/f"memperm_{R['name']}_configs.csv",index=False)
    return cfg

cfg1=report(R1,cur_mem,0.052,"INSTRUMENT 1 — memorization 1-NN")
cfg2=report(R2,cur_attr,0.0115,"INSTRUMENT 2 — attribute-only conditional-mode")
pd.DataFrame([
    {"instrument":"memorization_1nn","memb_tau05":R1["tau05"],"memb_tau01":R1["tau01"],
     "cur_label_tau05":0.052,"delta_tau05":R1["tau05"]-0.052,"fpr05":R1["fpr05"],"fpr01":R1["fpr01"],"n_cells":R1["n_cells"]},
    {"instrument":"attribute_only_cm","memb_tau05":R2["tau05"],"memb_tau01":R2["tau01"],
     "cur_label_tau05":0.0115,"delta_tau05":R2["tau05"]-0.0115,"fpr05":R2["fpr05"],"fpr01":R2["fpr01"],"n_cells":R2["n_cells"]},
]).to_csv(OUT/"memperm_global_summary.csv",index=False)
print("\nwrote memperm_global_summary.csv, memperm_{mem,attr}_perdataset.csv, memperm_{mem,attr}_configs.csv to",OUT)
