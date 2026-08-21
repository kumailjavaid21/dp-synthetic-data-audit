"""Phase 11 Track A - Corrected AIA on the 3 datasets not covered by Phase 10.

Adds oulad, uci_dropout, uci_heart_disease to the AIA member-vs-nonmember
axis with:
  - identity-release calibration per (dataset, attribute); attributes that
    fail (identity median AIA < 0.30) are EXCLUDED with reason
  - shuffle-equivalent null test = 95% bootstrap CI including zero
  - majority baseline reported per attribute
  - balanced-accuracy metric throughout (handles high-cardinality)
  - all generators x 5 eps x available seeds; pate_gan skips heart_disease
  - eps-slope per (dataset, gen, attr) with bootstrap CI

Reuses the validated 10E harness (numpy brute-force 1-NN, X_syn:=X_mem for
identity, 5000-cap size matching, disjoint train/test splits).

Sensitive attributes selected from public codebooks + prior ATTR_PANEL:
  oulad             : disability (2), imd_band (10)
  uci_dropout       : Gender (2), Nacionality (~20, high-card), Course (~17)
  uci_heart_disease : sex (2), cp (4), thal (3-4), age (high-card - test the trap)

Non-ASCII banned in prints.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
from dp_tabaudit.datasets import get_dataset

OUT = REPO / "outputs_v2" / "exhibits_8b"
DP_GRID = REPO / "outputs_v2" / "grid"
LADDER  = REPO / "outputs_v2_ladder" / "grid"

TRACK_A_PAIRS = [
    ("oulad",             "disability"),
    ("oulad",             "imd_band"),
    ("uci_dropout",       "Gender"),
    ("uci_dropout",       "Nacionality"),
    ("uci_dropout",       "Course"),
    ("uci_heart_disease", "sex"),
    ("uci_heart_disease", "cp"),
    ("uci_heart_disease", "thal"),
    ("uci_heart_disease", "age"),
]
SEEDS      = [11, 22, 33, 44, 55]
EPSILONS   = [0.5, 1.0, 2.0, 3.0, 5.0]
DP_GENERATORS = ["dp_aim", "mst", "dp_ctgan", "dp_diffusion", "dp_privbayes", "pate_gan"]
N_MATCH    = 5000
NOISE_P99  = 0.0323
N_BOOT     = 10000
CI_SEED    = 20260810
CALIB_THR  = 0.30


def _brute_1nn_predict(X_syn, y_syn, X_query, batch=500):
    n_q = X_query.shape[0]
    preds = np.empty(n_q, dtype=y_syn.dtype)
    syn_sq = (X_syn * X_syn).sum(axis=1)
    for i in range(0, n_q, batch):
        j = min(i + batch, n_q)
        q = X_query[i:j]
        q_sq = (q * q).sum(axis=1, keepdims=True)
        dist = q_sq + syn_sq[None, :] - 2 * (q @ X_syn.T)
        preds[i:j] = y_syn[np.argmin(dist, axis=1)]
    return preds


def _resolve_attr(df, spec):
    if spec in df.columns:
        u = sorted(set(df[spec].astype(str).tolist()))
        y = np.asarray(pd.Categorical(df[spec].astype(str), categories=u).codes)
        return y, [spec]
    ohe = [c for c in df.columns if str(c).startswith(spec + "_")]
    if not ohe: return None
    y = df[ohe].astype(np.float32).to_numpy().argmax(axis=1).astype(np.int64)
    return y, ohe


_split_cache = {}
def load_splits(ds, seed):
    if ds not in _split_cache:
        d = get_dataset(ds)
        _split_cache[ds] = (d.load_train(), d.load_test())
    tr, te = _split_cache[ds]
    n_target = min(N_MATCH, len(tr), len(te))
    tr_sub = tr.sample(n=n_target, random_state=seed).reset_index(drop=True)
    te_sub = te.sample(n=n_target, random_state=seed).reset_index(drop=True)
    return tr_sub, te_sub


def aia_one_cell(ds, gen, eps, seed, sensitive_attr, root):
    is_identity = (gen == "identity")
    synth_path = root / ds / gen / f"eps{eps}" / f"seed{seed}" / "synth.csv"
    if not synth_path.exists(): return None
    synth = pd.read_csv(synth_path)
    tr_sub, te_sub = load_splits(ds, seed)
    lab_mem = _resolve_attr(tr_sub, sensitive_attr)
    lab_non = _resolve_attr(te_sub, sensitive_attr)
    lab_syn = _resolve_attr(synth, sensitive_attr)
    if lab_mem is None or lab_non is None or lab_syn is None:
        return {"skipped": "no_labels"}
    y_mem, drop_cols = lab_mem
    y_non, _         = lab_non
    y_syn, _         = lab_syn
    common_cols = [c for c in tr_sub.columns
                    if c in te_sub.columns and c in synth.columns
                    and c not in drop_cols
                    and str(c).lower() not in {"target","target_bin","label","y"}]
    X_mem = tr_sub[common_cols].astype(np.float32).to_numpy()
    X_non = te_sub[common_cols].astype(np.float32).to_numpy()
    X_syn = synth[common_cols].astype(np.float32).to_numpy()
    assert len(y_mem) == len(y_non)
    KNN_CAP = 5000
    rng = np.random.default_rng(seed)
    if is_identity:
        X_syn = X_mem.copy(); y_syn = y_mem.copy()
    else:
        if X_syn.shape[0] > KNN_CAP:
            idx = rng.choice(X_syn.shape[0], size=KNN_CAP, replace=False)
            X_syn = X_syn[idx]; y_syn = y_syn[idx]
    if X_syn.shape[0] < 2 or len(np.unique(y_syn)) < 2:
        return {"skipped": "degenerate_synth_labels"}
    pred_mem = _brute_1nn_predict(X_syn, y_syn, X_mem)
    pred_non = _brute_1nn_predict(X_syn, y_syn, X_non)
    try:
        bal_mem = float(balanced_accuracy_score(y_mem, pred_mem))
        bal_non = float(balanced_accuracy_score(y_non, pred_non))
    except Exception:
        return {"skipped": "bal_acc_failed"}
    # Majority baseline: from real train
    vals, counts = np.unique(y_mem, return_counts=True)
    maj = int(vals[np.argmax(counts)])
    base_maj = float((y_non == maj).sum() / max(len(y_non), 1))
    n_classes = int(len(np.union1d(y_mem, y_non)))
    return {"bal_mem": bal_mem, "bal_non": bal_non,
             "aia_advantage": bal_mem - bal_non,
             "n_mem": len(y_mem), "n_non": len(y_non),
             "n_classes": n_classes, "baseline_majority": base_maj}


def boot_median_ci(arr, n_boot=N_BOOT, seed=CI_SEED):
    a = np.asarray(arr, dtype=np.float64); a = a[np.isfinite(a)]
    if len(a) == 0: return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.median(a[idx], axis=1)
    return float(np.median(a)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    print("=" * 78)
    print("Phase 11 Track A - Corrected AIA on 3 new datasets")
    print("=" * 78)
    print(f"NOISE_P99 = +{NOISE_P99:.4f}   identity-calibration threshold = +{CALIB_THR:.2f}")
    print()

    # -------------------------------------------------------------
    # STEP 1: identity-release calibration per (dataset, attribute)
    # -------------------------------------------------------------
    print("=" * 78)
    print("STEP 1 - Identity-release calibration (attribute must have identity AIA median > 0.30)")
    print("=" * 78)
    id_rows = []
    for ds, sa in TRACK_A_PAIRS:
        for seed in SEEDS:
            r = aia_one_cell(ds, "identity", 1.0, seed, sa, LADDER)
            if r is None or "skipped" in r:
                print(f"  {ds:22s} {sa:16s} seed={seed}  SKIP: {r.get('skipped', 'None') if r else 'file missing'}")
                continue
            r.update({"dataset": ds, "sensitive_attr": sa, "seed": seed,
                      "generator": "identity", "epsilon": 1.0})
            id_rows.append(r)
    id_df = pd.DataFrame(id_rows)
    id_df.to_csv(OUT / "11TA_identity_calibration.csv", index=False)

    print(f"\n{'dataset':22s} {'attr':16s} {'n_seeds':>7s} {'n_classes':>9s} {'bal_mem_med':>11s} {'bal_non_med':>11s} {'AIA_med':>9s} {'PASS?':>6s}")
    passing = []
    excluded = []
    for (ds, sa), sub in id_df.groupby(["dataset", "sensitive_attr"]):
        bal_mem_med = float(sub["bal_mem"].median())
        bal_non_med = float(sub["bal_non"].median())
        aia_med     = float(sub["aia_advantage"].median())
        n_cls       = int(sub["n_classes"].median())
        pass_flag = aia_med > CALIB_THR
        marker = "PASS" if pass_flag else "FAIL"
        print(f"{ds:22s} {sa:16s} {len(sub):>7d} {n_cls:>9d} {bal_mem_med:>11.3f} {bal_non_med:>11.3f} {aia_med:>+9.3f} {marker:>6s}")
        if pass_flag: passing.append((ds, sa))
        else: excluded.append({"dataset": ds, "sensitive_attr": sa,
                                 "identity_aia_median": aia_med,
                                 "n_classes": n_cls,
                                 "reason": f"identity_median={aia_med:+.3f} < {CALIB_THR:.2f}"})
    if excluded:
        print(f"\nExcluded attributes (failed identity calibration):")
        for e in excluded:
            print(f"  {e['dataset']:22s} {e['sensitive_attr']:16s} n_classes={e['n_classes']}  "
                   f"reason={e['reason']}")
    pd.DataFrame(excluded).to_csv(OUT / "11TA_excluded_attrs.csv", index=False)
    print(f"\nPassing attributes: {len(passing)} of {len(TRACK_A_PAIRS)}")
    for ds, sa in passing:
        print(f"  {ds:22s} {sa:16s}")

    if not passing:
        print("\nNo attribute passed calibration - stopping.")
        return 1

    # -------------------------------------------------------------
    # STEP 2: DP grid AIA on the passing (dataset, attribute) pairs
    # -------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STEP 2 - DP grid AIA on calibration-passing attributes")
    print("=" * 78)
    dp_rows = []
    total = len(passing) * len(DP_GENERATORS) * len(EPSILONS) * len(SEEDS)
    i = 0
    t0 = time.time()
    for ds, sa in passing:
        for gen in DP_GENERATORS:
            for eps in EPSILONS:
                for seed in SEEDS:
                    i += 1
                    r = aia_one_cell(ds, gen, eps, seed, sa, DP_GRID)
                    if r is None or "skipped" in r: continue
                    r.update({"dataset": ds, "sensitive_attr": sa, "seed": seed,
                              "generator": gen, "epsilon": eps})
                    dp_rows.append(r)
                    if i % 60 == 0:
                        dt = time.time() - t0
                        eta = dt / i * (total - i)
                        print(f"  progress {i}/{total} ({100*i/total:.0f}%)  eta={eta/60:.1f}m", flush=True)
    dp_df = pd.DataFrame(dp_rows)
    dp_df.to_csv(OUT / "11TA_dp_grid_aia.csv", index=False)
    print(f"\nWrote {OUT / '11TA_dp_grid_aia.csv'} ({len(dp_df)} rows)")

    # -------------------------------------------------------------
    # STEP 3: per (dataset, generator, attribute) medians + 95% CI
    # -------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STEP 3 - Per (dataset, generator, attribute) medians + 95% CIs")
    print("  * = median > NOISE_P99   ! = CI excludes zero")
    print("=" * 78)
    triples_out = []
    for (ds, gen, sa), sub in dp_df.groupby(["dataset", "generator", "sensitive_attr"]):
        vals = sub["aia_advantage"].to_numpy()
        m, lo, hi = boot_median_ci(vals)
        excl_zero = (lo > 0.0) or (hi < 0.0)
        gt_p99 = m > NOISE_P99
        triples_out.append({"dataset": ds, "generator": gen, "sensitive_attr": sa,
                             "n_cells": len(sub), "median": m,
                             "ci_lo": lo, "ci_hi": hi,
                             "ci_excludes_zero": excl_zero,
                             "median_gt_noise_p99": gt_p99})
    trip_df = pd.DataFrame(triples_out)
    trip_df.to_csv(OUT / "11TA_dp_grid_ci.csv", index=False)

    for ds, sa in passing:
        print(f"\n[{ds} x {sa}]")
        print(f"  {'generator':14s} {'n':>4s} {'median':>10s} {'CI_lo':>10s} {'CI_hi':>10s} {'flags':>8s}")
        for gen in DP_GENERATORS:
            row = trip_df[(trip_df["dataset"]==ds) & (trip_df["generator"]==gen) & (trip_df["sensitive_attr"]==sa)]
            if not len(row):
                print(f"  {gen:14s} (no cells - possibly SKIP or missing synth)")
                continue
            r = row.iloc[0]
            flags = ("!" if r["ci_excludes_zero"] else " ") + ("*" if r["median_gt_noise_p99"] else " ")
            print(f"  {gen:14s} {int(r['n_cells']):>4d} {r['median']:>+10.4f} "
                   f"{r['ci_lo']:>+10.4f} {r['ci_hi']:>+10.4f} {flags:>8s}")

    n_excl = int(trip_df["ci_excludes_zero"].sum())
    n_p99  = int(trip_df["median_gt_noise_p99"].sum())
    print(f"\nSummary: {n_excl}/{len(trip_df)} triples have CI excluding zero; "
          f"{n_p99}/{len(trip_df)} have median > NOISE_P99")

    # -------------------------------------------------------------
    # STEP 4: eps-slope per (dataset, generator, attribute) with CI
    # -------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STEP 4 - eps-slope per triple + bootstrap median CI over triples")
    print("=" * 78)
    slope_rows = []
    for (ds, gen, sa), sub in dp_df.groupby(["dataset", "generator", "sensitive_attr"]):
        sub = sub.dropna(subset=["aia_advantage", "epsilon"])
        if len(sub) < 3: continue
        x = np.log(sub["epsilon"].to_numpy()); y = sub["aia_advantage"].to_numpy()
        if x.std() < 1e-9: continue
        A = np.column_stack([x, np.ones_like(x)])
        b, *_ = np.linalg.lstsq(A, y, rcond=None)
        slope_rows.append({"dataset": ds, "generator": gen, "sensitive_attr": sa,
                            "slope": float(b[0]), "n": len(sub)})
    slp_df = pd.DataFrame(slope_rows)
    slp_df.to_csv(OUT / "11TA_eps_slope.csv", index=False)
    if len(slp_df):
        m_med, lo_med, hi_med = boot_median_ci(slp_df["slope"].to_numpy())
        n_slp_gt_p99 = int((slp_df["slope"].abs() > NOISE_P99).sum())
        print(f"  n triples with slope: {len(slp_df)}")
        print(f"  median slope: point={m_med:+.5f}  CI=[{lo_med:+.5f}, {hi_med:+.5f}]  includes_zero={not ((lo_med > 0) or (hi_med < 0))}")
        print(f"  |mean| slope: {slp_df['slope'].abs().mean():+.5f}")
        print(f"  slopes with |slope| > NOISE_P99: {n_slp_gt_p99}/{len(slp_df)}")

    # -------------------------------------------------------------
    # STEP 5: 6-dataset table (existing 3 + new 3)
    # -------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STEP 5 - 6-dataset AIA table (existing + Track A)")
    print("=" * 78)
    old = pd.read_csv(OUT / "10E_dp_grid_aia.csv")
    combined = pd.concat([
        old.assign(source="10E").rename(columns={"aia_advantage":"aia_advantage"}),
        dp_df.assign(source="11TA")
    ], ignore_index=True)
    print(f"{'dataset':22s} {'n_cells':>7s} {'pooled_med':>10s} {'CI_lo':>10s} {'CI_hi':>10s}")
    ds_seen = list(dict.fromkeys(combined["dataset"].tolist()))
    for ds in ds_seen:
        sub = combined[combined["dataset"] == ds]
        m, lo, hi = boot_median_ci(sub["aia_advantage"].to_numpy())
        print(f"{ds:22s} {len(sub):>7d} {m:>+10.4f} {lo:>+10.4f} {hi:>+10.4f}")

    # Verdict
    print("\n" + "=" * 78)
    print("TRACK A VERDICT")
    print("=" * 78)
    max_median = float(trip_df["median"].max()) if len(trip_df) else float("nan")
    argmax_key = trip_df.iloc[trip_df["median"].idxmax()][["dataset","generator","sensitive_attr","median","ci_lo","ci_hi"]].to_dict() if len(trip_df) else None
    print(f"Max (dataset, generator, attr) median on Track A grid: {max_median:+.4f}")
    if argmax_key: print(f"  at: {argmax_key}")
    if max_median > NOISE_P99:
        print(">>> POSITIVE FINDING - a Track A cell exceeds NOISE_P99. Investigate.")
    else:
        print(">>> NULL HOLDS on the 3 new datasets. Combined with the existing 3, "
              "the null now covers 6/6 datasets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
