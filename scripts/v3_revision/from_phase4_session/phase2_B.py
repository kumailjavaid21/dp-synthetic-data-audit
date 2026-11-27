# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase2_B.py --project-root D:\myproject
"""Phase 2 - Part B: utility evidence over the grid (cached synth).

Per (dataset, generator, eps, seed): marginal error (mean TV over all 1-way
marginals + a fixed random set of 2-way marginals), TSTR AUC (train on synth,
test on real test, dataset's standard binary target), and a fixed random
range/count query-accuracy set. Then utility-vs-eps and a degeneracy
cross-reference against Part A's measured panel. Writes to outputs_v3/phase2/.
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

REPO=Path(_bdma_paths.path(r"D:\myproject"));
if str(REPO) not in sys.path: sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
OUT=REPO/"outputs_v3"/"phase2"; OUT.mkdir(parents=True,exist_ok=True)
GRID=REPO/"outputs_v2"/"grid"
TARGET={"acs_pums":"employed","uci_adult":"income_high","uci_bank_marketing":"subscribed",
        "oulad":"target","uci_dropout":"target_bin","uci_heart_disease":"heart_disease"}
GENS=["dp_aim","mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"]
EPS=[0.5,1.0,2.0,3.0,5.0]; SEEDS=[11,22,33,44,55]; CAP=5000
N2WAY=50; NQUERY=200; MARG_SEED=12345; QSEED=777

def col_encoder(real, col):
    """Return a function x->bin-index and the number of bins, from real-train."""
    s=pd.to_numeric(real[col],errors="coerce")
    uniq=np.unique(s.dropna().to_numpy())
    if len(uniq)<=10:   # categorical / low-card: snap to nearest known value
        cats=uniq
        def enc(x):
            v=pd.to_numeric(pd.Series(x),errors="coerce").to_numpy(float)
            idx=np.abs(v[:,None]-cats[None,:]).argmin(1)   # nearest category
            return idx
        return enc,len(cats)
    lo,hi=float(np.nanmin(s)),float(np.nanmax(s)); edges=np.linspace(lo,hi,11)[1:-1]
    def enc(x):
        v=pd.to_numeric(pd.Series(x),errors="coerce").to_numpy(float)
        return np.clip(np.digitize(v,edges),0,10)
    return enc,11

def dist(enc,nbin,x):
    idx=enc(x); c=np.bincount(idx,minlength=nbin).astype(float);
    return c/max(c.sum(),1)

def tv(p,q): return 0.5*np.abs(p-q).sum()

def prep_dataset(ds):
    d=get_dataset(ds); tr=d.load_train(); te=d.load_test(); tgt=TARGET[ds]
    cols=[c for c in tr.columns]
    enc={c:col_encoder(tr,c) for c in cols}
    real1={c:dist(enc[c][0],enc[c][1],tr[c]) for c in cols}
    # fixed 2-way pairs
    rng=np.random.default_rng(MARG_SEED); feat=[c for c in cols if c!=tgt]
    allpairs=[(feat[i],feat[j]) for i in range(len(feat)) for j in range(i+1,len(feat))]
    pidx=rng.choice(len(allpairs),size=min(N2WAY,len(allpairs)),replace=False)
    pairs=[allpairs[k] for k in pidx]
    def joint(df,a,b):
        ea,na=enc[a]; eb,nb=enc[b]; ia=ea(df[a]); ib=eb(df[b])
        c=np.zeros(na*nb); np.add.at(c, ia*nb+ib, 1.0); return c/max(c.sum(),1)
    real2={(a,b):joint(tr,a,b) for a,b in pairs}
    # fixed random range/count queries
    qrng=np.random.default_rng(QSEED); queries=[]
    for _ in range(NQUERY):
        k=qrng.integers(1,4); qc=qrng.choice(len(feat),size=min(k,len(feat)),replace=False)
        preds=[]
        for ci in qc:
            c=feat[ci]; s=pd.to_numeric(tr[c],errors="coerce"); uq=np.unique(s.dropna().to_numpy())
            if len(uq)<=10:
                val=float(qrng.choice(uq)); preds.append((c,"eq",val))
            else:
                lo,hi=float(np.nanmin(s)),float(np.nanmax(s)); a,b=sorted(qrng.uniform(lo,hi,2)); preds.append((c,"rng",a,b))
        queries.append(preds)
    def qfrac(df,preds):
        m=np.ones(len(df),bool)
        for p in preds:
            v=pd.to_numeric(df[p[0]],errors="coerce").to_numpy(float)
            if p[1]=="eq": m&=np.isclose(np.round(v),round(p[2]),atol=0.5)
            else: m&=(v>=p[2])&(v<=p[3])
        return m.mean()
    realq=np.array([qfrac(tr,q) for q in queries])
    # TSTR real test
    yte=(pd.to_numeric(te[tgt],errors="coerce").to_numpy()>0.5).astype(int)
    featc=[c for c in cols if c!=tgt]
    Xte=te[featc].apply(pd.to_numeric,errors="coerce").fillna(0).to_numpy(float)
    return dict(tr=tr,te=te,tgt=tgt,cols=cols,featc=featc,enc=enc,real1=real1,pairs=pairs,
                real2=real2,joint=joint,queries=queries,realq=realq,qfrac=qfrac,Xte=Xte,yte=yte)

def utility_cell(P,synth):
    # cap synth
    s=synth
    if len(s)>CAP: s=s.sample(n=CAP,random_state=0).reset_index(drop=True)
    # marginals
    tv1=np.mean([tv(P["real1"][c],dist(P["enc"][c][0],P["enc"][c][1],s[c])) for c in P["cols"] if c in s.columns])
    tv2=np.mean([tv(P["real2"][(a,b)],P["joint"](s,a,b)) for (a,b) in P["pairs"] if a in s.columns and b in s.columns])
    marg_err=float((tv1+tv2)/2)
    # queries
    synq=np.array([P["qfrac"](s,q) for q in P["queries"]]); qacc=float(1-np.mean(np.abs(P["realq"]-synq)))
    # TSTR
    try:
        ys=(pd.to_numeric(s[P["tgt"]],errors="coerce").to_numpy()>0.5).astype(int)
        Xs=s[P["featc"]].apply(pd.to_numeric,errors="coerce").fillna(0).to_numpy(float)
        if len(np.unique(ys))<2: auc=float("nan")
        else:
            sc=StandardScaler().fit(Xs); clf=LogisticRegression(max_iter=200)
            clf.fit(sc.transform(Xs),ys)
            proba=clf.predict_proba(sc.transform(P["Xte"]))[:,1]
            auc=float(roc_auc_score(P["yte"],proba))
    except Exception:
        auc=float("nan")
    return dict(marginal_tv1=float(tv1),marginal_tv2=float(tv2),marginal_err=marg_err,
                tstr_auc=auc,query_acc=qacc)

rows=[]
for ds in TARGET:
    P=prep_dataset(ds)
    for gen in GENS:
        for eps in EPS:
            for seed in SEEDS:
                sp=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
                base={"dataset":ds,"generator":gen,"epsilon":eps,"seed":seed}
                if not sp.exists(): rows.append({**base,"status":"missing_synth"}); continue
                synth=pd.read_csv(sp)
                feat_nonfinite=int((~np.isfinite(synth[P["featc"]].apply(pd.to_numeric,errors="coerce").to_numpy(float))).sum())
                u=utility_cell(P,synth)
                rows.append({**base,"status":"ok","n_nonfinite_feat":feat_nonfinite,**u})
    print("  done",ds,flush=True)
U=pd.DataFrame(rows); U.to_csv(OUT/"B_utility_cells.csv",index=False)
print("utility cells:",len(U)," ok:",int((U.status=='ok').sum()))

# ---- utility vs eps per dataset ----
ok=U[U.status=="ok"]
print("\n"+"="*96); print("B. UTILITY vs EPS (median over seeds+generators per dataset)"); print("="*96)
print(f"{'dataset':20s} {'eps':>4s} {'marg_err':>9s} {'tstr_auc':>9s} {'query_acc':>9s}")
for ds in TARGET:
    for eps in EPS:
        s=ok[(ok.dataset==ds)&(ok.epsilon==eps)]
        if not len(s): continue
        print(f"{ds:20s} {eps:>4.1f} {s.marginal_err.median():>9.4f} {s.tstr_auc.median():>9.4f} {s.query_acc.median():>9.4f}")

# ---- degeneracy cross-reference ----
panel=pd.read_csv(OUT/"A_full_measured_panel.csv")
deg=panel.groupby(["dataset","generator","epsilon","seed"]).agg(
    any_degen=("is_degenerate","max"),
    frac_degen=("is_degenerate","mean"),
    max_adv=("aia_advantage",lambda s:np.nanmax(np.abs(s)))).reset_index()
xref=ok.merge(deg,on=["dataset","generator","epsilon","seed"],how="left")
xref.to_csv(OUT/"B_utility_degeneracy_xref.csv",index=False)
NOISE=0.0323
# utility by degeneracy status (constant-collapse cells vs normal)
print("\n"+"="*96); print("DEGENERACY x UTILITY cross-reference"); print("="*96)
degc=xref[xref.any_degen==1]; norc=xref[xref.any_degen==0]
print(f"cells with a constant-collapse attr: n={len(degc)}  median tstr_auc={degc.tstr_auc.median():.3f}  median marg_err={degc.marginal_err.median():.4f}")
print(f"cells all-normal                   : n={len(norc)}  median tstr_auc={norc.tstr_auc.median():.3f}  median marg_err={norc.marginal_err.median():.4f}")

# ---- the privacy-utility corner ----
print("\n"+"="*96); print("PRIVACY-UTILITY CORNER: cells with AIA|adv|>floor AND non-trivial utility")
print("="*96)
# bring per-cell adv (non-degenerate attr cells) + utility
cellpanel=panel[~panel.is_degenerate].merge(
    ok[["dataset","generator","epsilon","seed","tstr_auc","marginal_err","query_acc"]],
    on=["dataset","generator","epsilon","seed"],how="left")
cellpanel["abs_adv"]=cellpanel.aia_advantage.abs()
corner=cellpanel[(cellpanel.abs_adv>NOISE)&(cellpanel.tstr_auc>0.6)&(cellpanel.aia_advantage>0)]
print(f"non-degenerate attr-cells total: {len(cellpanel)}")
print(f"cells with POSITIVE adv>floor({NOISE}) AND tstr_auc>0.60: {len(corner)}")
if len(corner):
    print(corner.sort_values("aia_advantage",ascending=False)
          [["dataset","generator","epsilon","seed","sensitive_attr","aia_advantage","tstr_auc","marginal_err"]]
          .head(20).to_string(index=False))
else:
    print("  NONE.")
print("\nwrote B_* to",OUT)
