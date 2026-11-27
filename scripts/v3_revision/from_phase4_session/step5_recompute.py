# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/step5_recompute.py --project-root D:\myproject
"""Phase 1 - Step 5: recompute tie-robust summaries + eps-trend + targeted
checks + histograms + verdict inputs on the RE-ENCODED panel.
Writes to outputs_v3/phase1/step4_5/. Reads only phase1 outputs + step4 CSV."""
from __future__ import annotations
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import norm

REPO = Path(_bdma_paths.path(r"D:\myproject"))
P1   = REPO / "outputs_v3" / "phase1"
OUT  = P1 / "step4_5"
NOISE_P99 = 0.0323; N_BOOT = 10000; CI_SEED = 20260810
AFFECTED = {("acs_pums","AGEP"),("uci_bank_marketing","age"),("uci_heart_disease","age")}

# ---- build re-encoded full panel ----
old = pd.read_csv(P1 / "cell_classification.csv")
old["key"] = list(zip(old.dataset, old.sensitive_attr))
old = old[~old["key"].isin(AFFECTED)].copy()           # drop original age rows
keep = ["dataset","generator","epsilon","seed","sensitive_attr","bal_mem","bal_non",
        "aia_advantage","n_classes","n_mem","n_non","cell_class"]
old = old[keep]

new = pd.read_csv(OUT / "step4_reencoded_aia.csv")
new = new[new.status=="ok"].copy()
# re-encoded cell degeneracy: constant predictor iff NN emits a single band on both sides
new["cell_class"] = np.where(
    (new["n_pred_classes_mem"]<=1) & (new["n_pred_classes_non"]<=1),
    "degenerate_constant_predictor", "normal")
new = new[keep]

panel = pd.concat([old, new], ignore_index=True)
panel["is_degenerate"] = panel["cell_class"]!="normal"
panel.to_csv(OUT / "step5_reencoded_panel.csv", index=False)

# ---- estimators ----
def _bi(n,nb,seed): return np.random.default_rng(seed).integers(0,n,size=(nb,n))
def boot_median_ci(a,nb=N_BOOT,seed=CI_SEED):
    x=np.asarray(a,float); x=x[np.isfinite(x)]
    if len(x)==0: return (np.nan,)*3
    b=np.median(x[_bi(len(x),nb,seed)],axis=1); return float(np.median(x)),float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
def bca_mean_ci(a,nb=N_BOOT,seed=CI_SEED,alpha=0.05):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; n=len(x)
    if n<2: return (float(x.mean()) if n else np.nan, np.nan, np.nan)
    th=float(x.mean()); boots=x[_bi(n,nb,seed)].mean(axis=1)
    p=min(max(np.mean(boots<th),1/(nb+1)),1-1/(nb+1)); z0=norm.ppf(p)
    jk=(x.sum()-x)/(n-1); jb=jk.mean()
    den=6.0*(np.sum((jb-jk)**2)**1.5); acc=(np.sum((jb-jk)**3)/den) if den else 0.0
    def adj(z): return norm.cdf(z0+(z0+z)/(1-acc*(z0+z)))
    lo=float(np.percentile(boots,100*adj(norm.ppf(alpha/2))))
    hi=float(np.percentile(boots,100*adj(norm.ppf(1-alpha/2))))
    return th,lo,hi
def hl(a):
    x=np.asarray(a,float); x=x[np.isfinite(x)]
    if len(x)==0: return np.nan
    i,j=np.triu_indices(len(x),0); return float(np.median((x[i]+x[j])/2))
def frac_fl(a,thr=NOISE_P99):
    x=np.asarray(a,float); x=x[np.isfinite(x)]; return float(np.mean(np.abs(x)>thr)) if len(x) else np.nan
def summ(a):
    med,ml,mh=boot_median_ci(a); mean,bl,bh=bca_mean_ci(a)
    return dict(n=int(np.sum(np.isfinite(a))),old_median=med,med_ci_lo=ml,med_ci_hi=mh,
                mean=mean,bca_lo=bl,bca_hi=bh,hl=hl(a),frac_fl=frac_fl(a),
                excl0=(bl>0)or(bh<0),gt_floor=abs(mean)>NOISE_P99)

clean = panel[~panel.is_degenerate]
rows=[]
for ds,s in clean.groupby("dataset"): rows.append({"scope_type":"dataset","scope":ds,**summ(s.aia_advantage.to_numpy())})
for gn,s in clean.groupby("generator"): rows.append({"scope_type":"generator","scope":gn,**summ(s.aia_advantage.to_numpy())})
for (ds,gn),s in clean.groupby(["dataset","generator"]): rows.append({"scope_type":"dataset_x_generator","scope":f"{ds} | {gn}",**summ(s.aia_advantage.to_numpy())})
rows.append({"scope_type":"pooled","scope":"POOLED_ALL",**summ(clean.aia_advantage.to_numpy())})
summary=pd.DataFrame(rows); summary.to_csv(OUT/"step5_summaries.csv",index=False)

# ---- eps-trend: slope of adv vs log(eps), bootstrap CI over cells ----
def slope_ci(sub,nb=2000,seed=CI_SEED):
    sub=sub.dropna(subset=["aia_advantage","epsilon"])
    x=np.log(sub.epsilon.to_numpy(float)); y=sub.aia_advantage.to_numpy(float)
    if len(x)<5 or x.std()<1e-9: return (np.nan,np.nan,np.nan,len(x))
    A=np.column_stack([x,np.ones_like(x)]); b=np.linalg.lstsq(A,y,rcond=None)[0][0]
    rng=np.random.default_rng(seed); bs=np.empty(nb)
    for i in range(nb):
        idx=rng.integers(0,len(x),len(x)); Ai=np.column_stack([x[idx],np.ones(len(x))])
        bs[i]=np.linalg.lstsq(Ai,y[idx],rcond=None)[0][0]
    return float(b),float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5)),len(x)
tr=[]
for ds,s in clean.groupby("dataset"):
    b,lo,hi,n=slope_ci(s); tr.append({"scope":ds,"slope":b,"ci_lo":lo,"ci_hi":hi,"n":n,
        "trend":("positive" if (lo>0) else "negative" if (hi<0) else "flat")})
b,lo,hi,n=slope_ci(clean); tr.append({"scope":"POOLED_ALL","slope":b,"ci_lo":lo,"ci_hi":hi,"n":n,
    "trend":("positive" if (lo>0) else "negative" if (hi<0) else "flat")})
# also per-eps mean for the two signal datasets
trend_df=pd.DataFrame(tr); trend_df.to_csv(OUT/"step5_eps_trend.csv",index=False)

# ---- histograms (text + PNG attempt) ----
EDGES=[-1,-0.2,-0.1,-0.05,-0.02,-1e-9,1e-9,0.02,0.05,0.1,0.2,1]
LABS=["<-0.2","-0.2..-0.1","-0.1..-0.05","-0.05..-0.02","-0.02..0-","==0","0+..0.02","0.02..0.05","0.05..0.1","0.1..0.2",">0.2"]
hist_txt={}
for ds in sorted(clean.dataset.unique()):
    v=clean[clean.dataset==ds].aia_advantage.to_numpy(); h,_=np.histogram(v,EDGES); hist_txt[ds]=list(zip(LABS,h.tolist()))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    dss=sorted(clean.dataset.unique()); fig,axes=plt.subplots(2,3,figsize=(15,8))
    for ax,ds in zip(axes.ravel(),dss):
        v=clean[clean.dataset==ds].aia_advantage.to_numpy()
        ax.hist(v,bins=40,color="#4C78A8"); ax.axvline(0,color="k",lw=0.8)
        ax.axvline(NOISE_P99,color="#E45756",ls="--",lw=0.8); ax.axvline(-NOISE_P99,color="#E45756",ls="--",lw=0.8)
        ax.set_title(f"{ds} (n={len(v)}, mean={v.mean():+.4f})",fontsize=9); ax.set_xlabel("Adv_AIA")
    for ax in axes.ravel()[len(dss):]: ax.axis("off")
    plt.suptitle("Re-encoded Adv_AIA per dataset (degenerate cells excluded; red dashed = +/-NOISE_P99)")
    plt.tight_layout(); plt.savefig(OUT/"step5_histograms.png",dpi=120); png="step5_histograms.png"
except Exception as ex:
    png=f"(matplotlib unavailable: {ex})"

# ---- targeted checks ----
def per_eps_means(ds):
    s=clean[clean.dataset==ds]; return s.groupby("epsilon").aia_advantage.mean().round(5).to_dict()

# (c) privbayes missingness on acs/bank + any nonfinite in step4
s4=pd.read_csv(OUT/"step4_reencoded_aia.csv")
miss=s4[(s4.generator=="dp_privbayes") & (s4.dataset.isin(["acs_pums","uci_bank_marketing"]))]
miss_ct=miss.groupby(["dataset","status"]).size().unstack(fill_value=0)

# (b) heart per-side n and class balance
heart=clean[clean.dataset=="uci_heart_disease"]

# ================= print =================
pd.set_option("display.width",240)
def f(x,p=5): return f"{x:+.{p}f}" if isinstance(x,(int,float,np.floating)) and np.isfinite(x) else str(x)
print("="*100); print("STEP 5 - RE-ENCODED PANEL SUMMARIES (degenerate cells excluded)"); print("="*100)
print(f"panel cells={len(panel)}  normal={int((~panel.is_degenerate).sum())}  degenerate={int(panel.is_degenerate.sum())}")
print(f"\n{'scope_type':20s} {'scope':26s} {'n':>4s} {'mean':>10s} {'BCa CI':>24s} {'HL':>9s} {'med+CI':>22s} {'excl0':>5s} {'>fl':>4s} {'frac>fl':>7s}")
for _,r in summary.iterrows():
    print(f"{r.scope_type:20s} {r.scope:26s} {int(r.n):>4d} {f(r['mean']):>10s} [{f(r.bca_lo)},{f(r.bca_hi)}] "
          f"{f(r.hl):>9s} {f(r.old_median,4)}[{f(r.med_ci_lo,4)},{f(r.med_ci_hi,4)}] "
          f"{('YES' if r.excl0 else 'no'):>5s} {('YES' if r.gt_floor else 'no'):>4s} {r.frac_fl:>7.3f}")

print("\n"+"="*100); print("EPS-TREND: slope of Adv_AIA vs log(eps), 95% bootstrap CI"); print("="*100)
for _,r in trend_df.iterrows():
    print(f"  {r.scope:20s} n={int(r.n):>4d}  slope={f(r.slope,5):>9s}  CI=[{f(r.ci_lo,5)},{f(r.ci_hi,5)}]  -> {r.trend}")

print("\n"+"="*100); print("TARGETED CHECKS"); print("="*100)
for ds in ["acs_pums","uci_dropout"]:
    r=summary[(summary.scope_type=="dataset")&(summary.scope==ds)].iloc[0]
    print(f"(a) {ds}: mean={f(r['mean'])} BCa=[{f(r.bca_lo)},{f(r.bca_hi)}] excl0={'YES' if r.excl0 else 'no'} "
          f">floor={'YES' if r.gt_floor else 'no'};  per-eps mean={per_eps_means(ds)}")
rb=summary[(summary.scope_type=="dataset")&(summary.scope=="uci_heart_disease")].iloc[0]
print(f"(b) uci_heart_disease: mean={f(rb['mean'])} BCa=[{f(rb.bca_lo)},{f(rb.bca_hi)}] excl0={'YES' if rb.excl0 else 'no'}")
print(f"    per-side n: n_mem median={int(heart.n_mem.median())}, range=[{int(heart.n_mem.min())},{int(heart.n_mem.max())}]  (cells={len(heart)})")
print(f"    heart mst cleaned: ", end="")
hm=clean[(clean.dataset=='uci_heart_disease')&(clean.generator=='mst')]
rm,lm,hm2=bca_mean_ci(hm.aia_advantage.to_numpy()); print(f"n={len(hm)} mean={f(rm)} BCa=[{f(lm)},{f(hm2)}]")
print(f"(c) dp_privbayes missingness on acs/bank:\n{miss_ct.to_string()}")
nf=int((s4.status=='nonfinite_synth_features').sum()); print(f"    nonfinite-feature cells across step4: {nf}; degenerate_synth_labels: {int((s4.status=='degenerate_synth_labels').sum())}; missing_synth total: {int((s4.status=='missing_synth').sum())}")

print("\n"+"="*100); print("HISTOGRAMS (text; PNG:",png,")"); print("="*100)
for ds,h in hist_txt.items():
    r=summary[(summary.scope_type=='dataset')&(summary.scope==ds)].iloc[0]
    print(f"  {ds:20s} (n={int(r.n)}, mean={f(r['mean'])}): "+" ".join(f"{lab}:{c}" for lab,c in h if c>0))
print("\nwrote step5_* to", OUT)
