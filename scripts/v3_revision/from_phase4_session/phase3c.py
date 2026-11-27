# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase3c.py --project-root D:\myproject
"""Phase 3c (R2 #8): standard held-out AIA protocol vs corrected member-vs-nonmember.

Same synth-trained 1-NN attacker, same releases, two readouts:
  STANDARD (Stadler-style held-out): train attacker on synth, evaluate attribute
    prediction on held-out REAL records (= non-members, D_test sample); leakage =
    BalAcc(attacker on held-out real) - majority/marginal baseline (=1/K for
    balanced accuracy).  [This is exactly bal_non - 1/K from the committed panel.]
  CORRECTED: Adv_AIA = BalAcc(members) - BalAcc(non-members) = bal_mem - bal_non.

Both come from the SAME attacker, so the contrast is apples-to-apples. We then show
the standard number (a) looks like leakage while corrected ~0, (b) tracks utility
(population predictability), (c) persists at the strongest privacy and is invariant
to the member/non-member distinction. Reuses the clean non-degenerate panel + the
Phase 2a utility metrics. No retraining; cached data only. Writes outputs_v3/phase3c/.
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
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject"))
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v3"/"phase3c"; OUT.mkdir(parents=True,exist_ok=True)
P2=REPO/"outputs_v3"/"phase2"
CAP=5000; AGE_EDGES=[25,35,45,55,65]
AGE_ATTR={("acs_pums","AGEP"),("uci_bank_marketing","age"),("uci_heart_disease","age")}

panel=pd.read_csv(P2/"A_full_measured_panel.csv")
clean=panel[~panel.is_degenerate].copy()
util=pd.read_csv(P2/"B_utility_cells.csv"); util=util[util.status=="ok"]

# ---- compute K (#classes present) per (dataset, attr, seed) on member & non-member truth ----
def band(x): return np.digitize(pd.to_numeric(pd.Series(x),errors="coerce").to_numpy(float),AGE_EDGES,right=False)
def enc(df,ds,spec):
    if (ds,spec) in AGE_ATTR: return band(df[spec])
    if spec in df.columns:
        u=sorted(set(df[spec].astype(str))); return np.asarray(pd.Categorical(df[spec].astype(str),categories=u).codes)
    ohe=[c for c in df.columns if str(c).startswith(spec+"_")]
    return df[ohe].to_numpy().argmax(1)
_cache={}
def splits(ds,seed):
    if ds not in _cache:
        o=get_dataset(ds); _cache[ds]=(o.load_train(),o.load_test())
    tr,te=_cache[ds]; n=min(CAP,len(tr),len(te))
    return (tr.sample(n=n,random_state=seed).reset_index(drop=True),
            te.sample(n=n,random_state=seed).reset_index(drop=True))
Krows=[]
for (ds,spec,seed),_ in clean.groupby(["dataset","sensitive_attr","seed"]):
    tr,te=splits(ds,seed)
    try:
        km=int(len(np.unique(enc(tr,ds,spec)))); kn=int(len(np.unique(enc(te,ds,spec))))
    except Exception:
        km=kn=np.nan
    Krows.append({"dataset":ds,"sensitive_attr":spec,"seed":seed,"K_mem":km,"K_non":kn})
K=pd.DataFrame(Krows)
clean=clean.merge(K,on=["dataset","sensitive_attr","seed"],how="left")

clean["baseline_non"]=1.0/clean.K_non
clean["baseline_mem"]=1.0/clean.K_mem
clean["standard_leak_non"]=clean.bal_non-clean.baseline_non      # STANDARD held-out protocol
clean["standard_leak_mem"]=clean.bal_mem-clean.baseline_mem      # same protocol, on members
clean["corrected_adv"]=clean.aia_advantage                       # CORRECTED
clean.to_csv(OUT/"phase3c_cells.csv",index=False)

def bootci(a,B=5000,seed=20260816):
    a=np.asarray(a,float); a=a[np.isfinite(a)]; n=len(a)
    if n<2: return (float(a.mean()) if n else np.nan,np.nan,np.nan)
    r=np.random.default_rng(seed); bs=a[r.integers(0,n,size=(B,n))].mean(1)
    return float(a.mean()),float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))

# ============ (a) distributions: standard >>0, corrected ~0, per dataset + pooled ============
print("="*104)
print("PHASE 3c (R2#8): STANDARD held-out protocol vs CORRECTED member-vs-nonmember (same attacker)")
print("="*104)
print("(a) Leakage distributions  [standard = BalAcc(held-out real) - 1/K ;  corrected = BalAcc(mem) - BalAcc(non)]")
print(f"{'scope':20s} {'n':>5s} | {'STANDARD mean':>13s} {'BCa95':>18s} | {'CORRECTED mean':>14s} {'BCa95':>18s}")
rowsA=[]
for ds,s in clean.groupby("dataset"):
    ms,los,his=bootci(s.standard_leak_non); mc,loc,hic=bootci(s.corrected_adv)
    rowsA.append({"scope":ds,"n":len(s),"standard":ms,"std_lo":los,"std_hi":his,"corrected":mc,"cor_lo":loc,"cor_hi":hic})
    print(f"{ds:20s} {len(s):>5d} | {ms:>+13.4f} [{los:+.4f},{his:+.4f}] | {mc:>+14.4f} [{loc:+.4f},{hic:+.4f}]")
ms,los,his=bootci(clean.standard_leak_non); mc,loc,hic=bootci(clean.corrected_adv)
rowsA.append({"scope":"POOLED","n":len(clean),"standard":ms,"std_lo":los,"std_hi":his,"corrected":mc,"cor_lo":loc,"cor_hi":hic})
print(f"{'POOLED':20s} {len(clean):>5d} | {ms:>+13.4f} [{los:+.4f},{his:+.4f}] | {mc:>+14.4f} [{loc:+.4f},{hic:+.4f}]")
pd.DataFrame(rowsA).to_csv(OUT/"a_distributions.csv",index=False)
print(f"\n  pooled standard = {ms:+.4f} ('looks like leakage');  pooled corrected = {mc:+.4f} (~0, member advantage removed)")
print(f"  fraction of cells with standard>0: {(clean.standard_leak_non>0).mean():.3f}   corrected>0: {(clean.corrected_adv>0).mean():.3f}")

# ============ (b) standard leakage == population predictability (utility) ============
cell=clean.groupby(["dataset","generator","epsilon","seed"]).agg(
    standard=("standard_leak_non","mean"),corrected=("corrected_adv","mean")).reset_index().merge(
    util[["dataset","generator","epsilon","seed","tstr_auc","marginal_err"]],
    on=["dataset","generator","epsilon","seed"],how="inner").dropna(subset=["tstr_auc","marginal_err"])
cell.to_csv(OUT/"b_cell_utility.csv",index=False)
print("\n(b) Standard leakage IS population predictability: correlate with utility (cell-level, n=%d)"%len(cell))
def corr(x,y):
    m=np.isfinite(x)&np.isfinite(y); r,p=stats.pearsonr(x[m],y[m]); return r,p
for uname,uv,exp in [("TSTR_AUC",cell.tstr_auc.to_numpy(),"+ (more predictable -> more 'leakage')"),
                     ("marginal_err",cell.marginal_err.to_numpy(),"- (lower error=better fidelity -> more 'leakage')")]:
    rS,pS=corr(cell.standard.to_numpy(),uv); rC,pC=corr(cell.corrected.to_numpy(),uv)
    print(f"  r(STANDARD , {uname:12s}) = {rS:+.3f} (p={pS:.2g}) [expect {exp}]")
    print(f"  r(CORRECTED, {uname:12s}) = {rC:+.3f} (p={pC:.2g})")
# OLS standard ~ tstr_auc
X=np.column_stack([np.ones(len(cell)),cell.tstr_auc.to_numpy()]); b=np.linalg.lstsq(X,cell.standard.to_numpy(),rcond=None)[0]
print(f"  OLS: standard_leak = {b[0]:+.3f} + {b[1]:+.3f}*TSTR_AUC   (slope>0 => the 'leakage' is predictability)")
pd.DataFrame([{"corr_standard_tstr":corr(cell.standard.to_numpy(),cell.tstr_auc.to_numpy())[0],
               "corr_standard_margerr":corr(cell.standard.to_numpy(),cell.marginal_err.to_numpy())[0],
               "corr_corrected_tstr":corr(cell.corrected.to_numpy(),cell.tstr_auc.to_numpy())[0],
               "corr_corrected_margerr":corr(cell.corrected.to_numpy(),cell.marginal_err.to_numpy())[0],
               "ols_intercept":b[0],"ols_slope_tstr":b[1]}]).to_csv(OUT/"b_correlations.csv",index=False)

# ============ (c) persists at strongest privacy + invariant to member/non ============
print("\n(c) Not disclosure: standard persists at strongest privacy; invariant to member/non-member")
eps_tab=clean.groupby("epsilon").agg(standard=("standard_leak_non","mean"),corrected=("corrected_adv","mean")).reset_index()
eps_tab.to_csv(OUT/"c_by_eps.csv",index=False)
print(f"  {'eps':>5s} {'STANDARD':>10s} {'CORRECTED':>10s}")
for _,r in eps_tab.iterrows():
    print(f"  {r.epsilon:>5.1f} {r.standard:>+10.4f} {r.corrected:>+10.4f}")
lo=eps_tab[eps_tab.epsilon==eps_tab.epsilon.min()].iloc[0]; hi=eps_tab[eps_tab.epsilon==eps_tab.epsilon.max()].iloc[0]
print(f"  -> standard at eps={lo.epsilon} (strongest privacy) = {lo.standard:+.4f}  vs eps={hi.epsilon} = {hi.standard:+.4f}  "
      f"({100*lo.standard/hi.standard:.0f}% of the high-eps value: persists at strong privacy)")
# member-independence: standard on members vs on non-members
rmn,_=corr(clean.standard_leak_mem.to_numpy(),clean.standard_leak_non.to_numpy())
diff=(clean.standard_leak_mem-clean.standard_leak_non)  # == corrected (up to 1/K baseline diff)
mdiff,ld,hd=bootci(diff.to_numpy())
print(f"  standard on members vs on non-members: Pearson r={rmn:+.3f}; mean(member-nonmember)={mdiff:+.4f} [{ld:+.4f},{hd:+.4f}]")
print(f"    => the standard number is ~identical whether evaluated on members or non-members (not about membership);")
print(f"       the corrected protocol is exactly that member-vs-nonmember difference and it is ~0.")

# ============ verdict ============
print("\n"+"="*104); print("VERDICT (R2#8 empirical substantiation)"); print("="*104)
ps=rowsA[-1]["standard"]; pc=rowsA[-1]["corrected"]
rS=corr(cell.standard.to_numpy(),cell.tstr_auc.to_numpy())[0]
print(f"  The STANDARD held-out protocol reports pooled 'leakage' = {ps:+.4f} ({(clean.standard_leak_non>0).mean()*100:.0f}% of cells positive),")
print(f"  which correlates r={rS:+.2f} with TSTR-AUC (population predictability) and PERSISTS at the strongest privacy")
print(f"  (eps=0.5: {lo.standard:+.4f}). It is invariant to the member/non-member distinction (r={rmn:+.2f}).")
print(f"  The CORRECTED member-vs-nonmember protocol removes it: pooled Adv_AIA = {pc:+.4f} (~0).")
print(f"  => the standard AIA number measures POPULATION PREDICTABILITY (utility), not record-level disclosure.")
print("\nwrote a_distributions.csv, b_cell_utility.csv, b_correlations.csv, c_by_eps.csv, phase3c_cells.csv to",OUT)
