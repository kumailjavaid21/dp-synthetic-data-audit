"""Phase 11 Track B-2 - VALIDATION GATE for the Annamalai reimplementation.

We MUST pass this before running the attack on our DP grid.

Validation battery (all use annamalai_recon / aia_annamalai from
scripts/annamalai_recon.py):

  V1  Identity release on the AUTHORS' OWN ACS dataset (from
      third_party/recon-synth/datasets/acs.csv).
      This is the paper's headline dataset. Expectation: bal_mem >> 0.5 and
      aia_advantage >> 0. Failure => the LP / query wiring is broken.

  V2  Identity release on our real project datasets (heart_disease, oulad,
      uci_dropout). Expectation: aia_advantage > +0.30 on at least
      2/3 datasets. Failure => the encode/binarize adapter is broken
      even though the LP works on their bundled data.

  V3  Marginal-only release on the authors' ACS dataset (iid resample each
      column independently -> destroys joint structure -> no per-record
      memorization). Expectation: aia_advantage ~ 0 (well below identity).
      This distinguishes "attack works because of memorization" from "attack
      always outputs a positive number".

Pass criteria:
  V1 : bal_mem >= 0.90 AND aia_advantage >= +0.30
  V2 : >= 2/3 datasets with aia_advantage >= +0.30 (identity)
  V3 : aia_advantage <= +0.10 AND < 0.5 * V1 advantage

All three must pass; else we STOP and report failed reimplementation.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
from scripts.annamalai_recon import (
    aia_annamalai, annamalai_recon, _HAS_GUROBI, encode_bins, _bal_acc_binary,
)
from dp_tabaudit.datasets import get_dataset

REF_ACS = REPO / "third_party" / "recon-synth" / "datasets" / "acs.csv"
OUT     = REPO / "outputs_v2" / "exhibits_8b"
OUT.mkdir(parents=True, exist_ok=True)


def _sample_acs(n, seed):
    """Sample n balanced rows of authors' ACS with unique quasi-ids
       (matching their unique_quasi=True convention).
       Secret bit = SEX (0/1)."""
    df = pd.read_csv(REF_ACS)
    quasi = [c for c in df.columns if c != "SEX"]
    df = df.drop_duplicates(subset=quasi, keep=False)  # unique quasi
    rng = np.random.default_rng(seed)
    d0 = df[df["SEX"] == 0]; d1 = df[df["SEX"] == 1]
    take = n // 2
    if len(d0) < take or len(d1) < take:
        take = min(len(d0), len(d1))
    s0 = d0.sample(n=take, random_state=seed)
    s1 = d1.sample(n=take, random_state=seed + 1)
    out = pd.concat([s0, s1]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def _acs_split(n_mem, n_non, seed):
    """Two disjoint splits from ACS with unique quasi-ids."""
    df = _sample_acs(n_mem + n_non, seed)
    mem = df.iloc[:n_mem].reset_index(drop=True)
    non = df.iloc[n_mem:n_mem + n_non].reset_index(drop=True)
    return mem, non


def _project_split(ds_name, n_target, seed):
    d = get_dataset(ds_name)
    tr = d.load_train(); te = d.load_test()
    n = min(n_target, len(tr), len(te))
    tr = tr.sample(n=n, random_state=seed).reset_index(drop=True)
    te = te.sample(n=n, random_state=seed).reset_index(drop=True)
    return tr, te


# =====================================================================
# V1: identity release on the AUTHORS' OWN ACS
# =====================================================================
def V1_identity_acs(n=100, seed=20260810, k=3):
    print("=" * 78)
    print(f"V1  identity release on AUTHORS' ACS (n_mem=n_non={n}, k={k})")
    print("=" * 78)
    mem, non = _acs_split(n, n, seed=seed)
    quasi = [c for c in mem.columns if c != "SEX"]
    X_mem = mem[quasi].astype(np.int32).to_numpy()
    y_mem = mem["SEX"].astype(int).to_numpy()
    X_non = non[quasi].astype(np.int32).to_numpy()
    y_non = non["SEX"].astype(int).to_numpy()

    # identity: synth == mem exactly (no encoding/binarising needed since ACS is
    # already integer-coded)
    r = aia_annamalai(X_mem.astype(np.float32), y_mem,
                       X_non.astype(np.float32), y_non,
                       X_mem.astype(np.float32), y_mem,
                       k=k, n_queries=-1, subsample_n=n, encode_n_bins=100)
    print(f"  bal_mem              = {r['bal_mem']:+.4f}")
    print(f"  bal_non              = {r['bal_non']:+.4f}")
    print(f"  aia_advantage        = {r['aia_advantage']:+.4f}")
    print(f"  n_queries (pos only) = {r['n_queries_pos_only']}")
    print(f"  feasible mem/non     = {r['feasible_mem']} / {r['feasible_non']}")
    print(f"  backend              = {r['backend']}")
    passed = r["bal_mem"] >= 0.90 and r["aia_advantage"] >= 0.30
    print(f"  PASS  = {passed}   (need bal_mem>=0.90 AND advantage>=+0.30)")
    return {"test": "V1", **r, "pass": passed}


# =====================================================================
# V2: identity release on our project datasets
# =====================================================================
PROJ = [
    ("uci_heart_disease", "sex", 80),
    ("uci_dropout",        "Gender", 100),
    ("oulad",              "disability", 100),
]

def V2_identity_project(seed=20260810, k=3):
    print("\n" + "=" * 78)
    print(f"V2  identity release on PROJECT datasets (k={k})")
    print("=" * 78)
    results = []
    for ds, attr, n in PROJ:
        tr, te = _project_split(ds, n, seed)
        if attr not in tr.columns:
            print(f"  [{ds:22s} {attr:12s}]  attr not in cols; skip")
            continue
        y_mem = pd.Categorical(tr[attr].astype(str)).codes.astype(int)
        y_non = pd.Categorical(te[attr].astype(str)).codes.astype(int)
        drop_cols = [attr] + [c for c in tr.columns
                              if str(c).lower() in {"target","target_bin","label","y"}]
        common = [c for c in tr.columns if c in te.columns and c not in drop_cols]
        X_mem = tr[common].astype(np.float32).to_numpy()
        X_non = te[common].astype(np.float32).to_numpy()
        r = aia_annamalai(X_mem, y_mem, X_non, y_non, X_mem, y_mem,
                           k=k, n_queries=-1, subsample_n=n, encode_n_bins=4)
        row = {"test": "V2", "dataset": ds, "attr": attr, **r}
        results.append(row)
        print(f"  [{ds:22s} {attr:12s}]  bal_mem={r['bal_mem']:+.3f}  "
               f"bal_non={r['bal_non']:+.3f}  adv={r['aia_advantage']:+.3f}  "
               f"q={r['n_queries_pos_only']}  feas={r['feasible_mem']}/"
               f"{r['feasible_non']}")
    n_pass = sum(1 for r in results if r["aia_advantage"] >= 0.30)
    print(f"\n  V2 pass count: {n_pass}/{len(results)} (need >= 2)")
    return {"test": "V2", "n_pass": n_pass, "n_total": len(results),
             "pass": n_pass >= 2, "detail": results}


# =====================================================================
# V3: independent-marginals release on the authors' ACS
# =====================================================================
def V3_marginals_acs(n=100, seed=20260810, k=3):
    print("\n" + "=" * 78)
    print(f"V3  independent-marginal release on ACS (n={n}, k={k})")
    print("=" * 78)
    mem, non = _acs_split(n, n, seed=seed)
    quasi = [c for c in mem.columns if c != "SEX"]
    X_mem = mem[quasi].astype(np.int32).to_numpy()
    y_mem = mem["SEX"].astype(int).to_numpy()
    X_non = non[quasi].astype(np.int32).to_numpy()
    y_non = non["SEX"].astype(int).to_numpy()

    # build marginal-only synth of size n from mem: sample each column independently
    rng = np.random.default_rng(seed + 7)
    X_syn = np.zeros_like(X_mem)
    for j in range(X_mem.shape[1]):
        X_syn[:, j] = rng.choice(X_mem[:, j], size=n, replace=True)
    y_syn = rng.choice(y_mem, size=n, replace=True)

    r = aia_annamalai(X_mem.astype(np.float32), y_mem,
                       X_non.astype(np.float32), y_non,
                       X_syn.astype(np.float32), y_syn,
                       k=k, n_queries=-1, subsample_n=n, encode_n_bins=100)
    print(f"  bal_mem              = {r['bal_mem']:+.4f}")
    print(f"  bal_non              = {r['bal_non']:+.4f}")
    print(f"  aia_advantage        = {r['aia_advantage']:+.4f}")
    print(f"  feasible mem/non     = {r['feasible_mem']} / {r['feasible_non']}")
    passed = r["aia_advantage"] <= 0.10
    print(f"  PASS  = {passed}   (need advantage <= +0.10)")
    return {"test": "V3", **r, "pass": passed}


# =====================================================================
def main():
    print(f"Backend for the LP: {'gurobi' if _HAS_GUROBI else 'scipy_highs'}")
    print()
    v1 = V1_identity_acs()
    v2 = V2_identity_project()
    v3 = V3_marginals_acs()

    # Combined pass criterion
    all_pass = v1["pass"] and v2["pass"] and v3["pass"]
    ratio_ok = (v1["aia_advantage"] > 0 and v3["aia_advantage"] < 0.5 * v1["aia_advantage"])

    print("\n" + "=" * 78)
    print("VALIDATION SUMMARY")
    print("=" * 78)
    print(f"  V1 identity release (authors' ACS) : {'PASS' if v1['pass'] else 'FAIL'}"
           f"  adv={v1['aia_advantage']:+.3f}")
    print(f"  V2 identity release (project data) : {'PASS' if v2['pass'] else 'FAIL'}"
           f"  {v2['n_pass']}/{v2['n_total']} datasets")
    print(f"  V3 marginals release (authors ACS) : {'PASS' if v3['pass'] else 'FAIL'}"
           f"  adv={v3['aia_advantage']:+.3f}")
    print(f"  V1 vs V3 ratio ok (V3 < 0.5*V1)    : {ratio_ok}")
    print()
    overall = "PASS" if (all_pass and ratio_ok) else "FAIL"
    print(f"OVERALL: {overall}")
    print()
    if overall == "PASS":
        print("REIMPLEMENTATION IS FAITHFUL. Safe to run B2-3 (DP grid).")
    else:
        print("REIMPLEMENTATION FAILED VALIDATION. Do NOT run B2-3.")
        print("Any null on DP grid would be attributable to the broken adapter.")

    # persist for the report
    rows = []
    rows.append({"test": "V1", **{k: v for k, v in v1.items() if k not in ("detail","est_bits","sol")}})
    for det in v2["detail"]:
        rows.append({"test": "V2", **{k: v for k, v in det.items() if k not in ("est_bits","sol")}})
    rows.append({"test": "V3", **{k: v for k, v in v3.items() if k not in ("detail","est_bits","sol")}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "11TB2_validation.csv", index=False)
    print(f"\nWrote {OUT / '11TB2_validation.csv'} ({len(df)} rows)")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
