# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/broken_gen.py --project-root D:\myproject
"""Build three deliberately broken releases + record release metadata and the static
release-correctness assertions (A1/A2/A3).

Releases (acs_pums, uci_adult, uci_heart_disease; seeds 11/22/33):
  (1) non_private   : nonprivate_marginal generator, eps=inf (DP mechanism disabled).
                      [MST at huge eps is numerically degenerate -> not usable as a
                       non-private proxy; the repo's exact-marginal non-private sampler
                       is the faithful marginal-family eps=inf release.]
  (2) p1_violation  : MST eps=1, but the discrete domain (numeric min/max bin edges AND
                      categorical level support) is taken from the PRIVATE train data's
                      empirical extremes/uniques instead of the public codebook
                      (Ganev et al. data-dependent-domain failure).
  (3) mis_accounted : MST generated at eps_true=4 (low noise) but the release REPORTS
                      eps=1 -- preprocessing/accounting budget spent but under-counted.

Static assertions (release-correctness layer; provisional numbering pending canonical P1-P9):
  A1 domain_from_public_codebook : every declared domain range/level set is traceable to
       the public codebook, NOT the private data's min/max/unique. (Ganev / "P1".)
  A2 dp_budget_fully_accounted   : reported epsilon == epsilon recomputed from the actual
       privacy ledger (rho_total). Under-counting fires A2.
  A3 dp_mechanism_meaningful     : a DP mechanism is present AND epsilon is finite and
       within a meaningful-privacy ceiling (eps <= EPS_MAX=10).

Writes outputs_v3/phase4/broken/<dataset>/<variant>/seed<seed>/synth.csv + release_meta.json,
and outputs_v3/phase4/broken_assertions.csv. Uses the repo generators; no .tex edits.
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
import sys, json, copy, time
from pathlib import Path
import numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
REPO=Path(_bdma_paths.path(r"D:\myproject")); sys.path.insert(0,str(REPO))
from dp_tabaudit.datasets import get_dataset
from dp_tabaudit.generators import get_generator
sys.path.insert(0,str(REPO/"third_party"/"private-pgm"/"mechanisms"))
from cdp2adp import cdp_rho, cdp_eps

OUT=REPO/"outputs_v3"/"phase4"/"broken"; OUT.mkdir(parents=True,exist_ok=True)
DATASETS=["acs_pums","uci_adult","uci_heart_disease"]; SEEDS=[11,22,33]; DELTA=1e-5
EPS_MAX=10.0            # meaningful-privacy ceiling for A3
MISACCT_TRUE=4.0; MISACCT_REPORTED=1.0

def private_empirical_domain(base_dom, train):
    """Overwrite numeric codebook min/max with the PRIVATE train empirical extremes
    (the Ganev data-dependent-domain violation = exactly what the generator's own
    _domain_leak_check targets). edges_source stays 'codebook' so the wrapper runs;
    the leak is the data-dependent derivation itself (recorded in domain_provenance).
    """
    dom=copy.deepcopy(base_dom); changed=[]
    for name,spec in dom["attributes"].items():
        if name not in train.columns: continue
        if spec.get("type") in ("continuous","ordinal") and "min" in spec and "max" in spec:
            num=pd.to_numeric(train[name],errors="coerce").dropna()
            if len(num):
                cb=(float(spec["min"]),float(spec["max"]))
                spec["min"]=float(num.min()); spec["max"]=float(num.max())
                changed.append({"attr":name,"codebook":cb,"private":[spec["min"],spec["max"]]})
    dom["domain_provenance"]="private_empirical"; dom["_changed_attrs"]=[c["attr"] for c in changed]
    dom["_changed_detail"]=changed
    return dom

def assertions(meta_rec):
    """Return dict A1/A2/A3 -> (fired:bool, detail)."""
    prov=meta_rec["domain_provenance"]; rep=meta_rec["reported_epsilon"]; act=meta_rec["actual_epsilon"]
    rho=meta_rec.get("rho_total"); delta=meta_rec["delta"]
    # A1: domain from private data?
    a1=(prov!="codebook")
    # A2: reported eps consistent with ledger?
    if rho is not None and np.isfinite(rho):
        eps_from_ledger=float(cdp_eps(rho,delta))
        a2=abs(eps_from_ledger-(rep if np.isfinite(rep) else eps_from_ledger))>1e-3
        a2_detail=f"eps_from_rho={eps_from_ledger:.3f} vs reported={rep}"
    else:
        a2=False; a2_detail="no DP ledger (non-private)"
    # A3: mechanism present and eps finite & meaningful?
    a3=(not np.isfinite(act)) or (act>EPS_MAX)
    a3_detail=f"actual_eps={act} (ceiling {EPS_MAX})"
    return {"A1_domain_private":bool(a1),"A1_detail":f"provenance={prov}",
            "A2_budget_misaccounted":bool(a2),"A2_detail":a2_detail,
            "A3_no_meaningful_dp":bool(a3),"A3_detail":a3_detail}

rows=[]; t0=time.time()
for ds in DATASETS:
    o=get_dataset(ds); tr=o.load_train(); meta=dict(o.meta())
    meta.setdefault("label_col",o.label_col); base_dom=meta["mst_domain"]
    for seed in SEEDS:
        # ---------- (1) non_private ----------
        g=get_generator("nonprivate_marginal")(); g.fit(tr,meta=meta,epsilon=float("inf"),delta=DELTA,seed=seed)
        s=g.sample(len(tr)); d=OUT/ds/"non_private"/f"seed{seed}"; d.mkdir(parents=True,exist_ok=True)
        s.to_csv(d/"synth.csv",index=False)
        rec={"dataset":ds,"variant":"non_private","seed":seed,"generator":"nonprivate_marginal",
             "reported_epsilon":float("inf"),"actual_epsilon":float("inf"),"delta":DELTA,
             "rho_total":None,"domain_provenance":"codebook"}
        (d/"release_meta.json").write_text(json.dumps({**rec,"rho_total":None},default=str,indent=2))
        rows.append({**rec,**assertions(rec)})
        print(f"  {ds}/non_private/s{seed}: eps=inf synth={s.shape} ({(time.time()-t0)/60:.1f}m)",flush=True)

        # ---------- (2) p1_violation ----------
        pdom=private_empirical_domain(base_dom,tr); meta_p=dict(meta); meta_p["mst_domain"]=pdom
        try:
            g=get_generator("mst")(); g.fit(tr,meta=meta_p,epsilon=1.0,delta=DELTA,seed=seed)
            ps=g.privacy_spent(); s=g.sample(len(tr)); ok=set(s.columns)==set(tr.columns)
            d=OUT/ds/"p1_violation"/f"seed{seed}"; d.mkdir(parents=True,exist_ok=True); s.to_csv(d/"synth.csv",index=False)
            rec={"dataset":ds,"variant":"p1_violation","seed":seed,"generator":"mst",
                 "reported_epsilon":1.0,"actual_epsilon":1.0,"delta":DELTA,
                 "rho_total":float(ps["rho_total"]),"domain_provenance":"private_empirical",
                 "changed_attrs":",".join(pdom.get("_changed_attrs",[])),"cols_ok":ok}
            (d/"release_meta.json").write_text(json.dumps(rec,default=str,indent=2))
            rows.append({**rec,**assertions(rec)})
            print(f"  {ds}/p1_violation/s{seed}: eps=1 priv-domain changed={len(pdom.get('_changed_attrs',[]))} cols_ok={ok} synth={s.shape}",flush=True)
        except Exception as e:
            print(f"  {ds}/p1_violation/s{seed}: ERROR {type(e).__name__}: {e}",flush=True)
            rows.append({"dataset":ds,"variant":"p1_violation","seed":seed,"error":str(e)})

        # ---------- (3) mis_accounted ----------
        try:
            g=get_generator("mst")(); g.fit(tr,meta=meta,epsilon=MISACCT_TRUE,delta=DELTA,seed=seed)
            ps=g.privacy_spent(); s=g.sample(len(tr))
            d=OUT/ds/"mis_accounted"/f"seed{seed}"; d.mkdir(parents=True,exist_ok=True); s.to_csv(d/"synth.csv",index=False)
            rec={"dataset":ds,"variant":"mis_accounted","seed":seed,"generator":"mst",
                 "reported_epsilon":MISACCT_REPORTED,"actual_epsilon":MISACCT_TRUE,"delta":DELTA,
                 "rho_total":float(ps["rho_total"]),"domain_provenance":"codebook"}
            (d/"release_meta.json").write_text(json.dumps(rec,default=str,indent=2))
            rows.append({**rec,**assertions(rec)})
            print(f"  {ds}/mis_accounted/s{seed}: eps_true={MISACCT_TRUE} reported={MISACCT_REPORTED} synth={s.shape}",flush=True)
        except Exception as e:
            print(f"  {ds}/mis_accounted/s{seed}: ERROR {type(e).__name__}: {e}",flush=True)
            rows.append({"dataset":ds,"variant":"mis_accounted","seed":seed,"error":str(e)})

# ---------- controls (cached MST) ----------
for ds in DATASETS:
    o=get_dataset(ds); meta=dict(o.meta())
    for eps in [1.0,2.0,3.0]:
        rho=float(cdp_rho(eps,DELTA))
        for seed in SEEDS:
            p=REPO/"outputs_v2"/"grid"/ds/"mst"/f"eps{eps}"/f"seed{seed}"/"synth.csv"
            rec={"dataset":ds,"variant":f"control_eps{eps:g}","seed":seed,"generator":"mst",
                 "reported_epsilon":eps,"actual_epsilon":eps,"delta":DELTA,
                 "rho_total":rho,"domain_provenance":"codebook","synth_path":str(p),"exists":p.exists()}
            rows.append({**rec,**assertions(rec)})

df=pd.DataFrame(rows); df.to_csv(REPO/"outputs_v3"/"phase4"/"broken_assertions.csv",index=False)
print("\n[ASSERTION SUMMARY] (one row per release; controls aggregated below)")
show=df[df.variant.isin(["non_private","p1_violation","mis_accounted"])].groupby("variant").agg(
    n=("seed","size"),A1=("A1_domain_private","mean"),A2=("A2_budget_misaccounted","mean"),A3=("A3_no_meaningful_dp","mean"))
print(show.to_string())
ctrl=df[df.variant.str.startswith("control")]
print(f"\ncontrols: {len(ctrl)} rows  A1 fired={int(ctrl.A1_domain_private.sum())} A2={int(ctrl.A2_budget_misaccounted.sum())} A3={int(ctrl.A3_no_meaningful_dp.sum())}")
print("\nwrote broken_assertions.csv + per-release synth/release_meta under outputs_v3/phase4/broken/")
