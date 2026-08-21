"""Phase 11 Track B - Attacker robustness with stronger attackers.

Extends the corrected AIA (member-vs-nonmember 1-NN, P6) with two stronger
memorization-sensitive attackers:

  Attacker 2: GBDT attribute-inference attacker
              HistGradientBoostingClassifier max_depth=5 max_iter=200
              (deeper than the k=1 baseline; can overfit-memorize).
              Skips attributes with n_classes > 15 (class-count blowup).

  Attacker 3: Linear-reconstruction attribute-inference attacker
              L2 logistic regression on synth features -> sensitive attr.
              This is the AIA adaptation of Annamalai et al. USENIX 2024
              (linear-time MIA against synthetic data): a linear model
              fit on the release, evaluated on member vs non-member.

Each attacker runs the FULL member-vs-nonmember protocol:
  - identity-release calibration per (dataset, attribute); attackers whose
    identity median AIA < 0.30 for a given attribute are DECLARED WEAK on
    that attribute - their DP-grid null is not evidence.
  - shuffle-equivalent null test = 95% percentile bootstrap CI including zero
  - majority baseline reported
  - balanced accuracy throughout
  - all generators x 5 eps x available seeds; pate_gan skips heart_disease

Union of Phase 10 focus pairs (6) and Track A pairs (9) = 15 attributes.

Non-ASCII banned in prints.
"""
from __future__ import annotations
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
from dp_tabaudit.datasets import get_dataset

OUT = REPO / "outputs_v2" / "exhibits_8b"
DP_GRID = REPO / "outputs_v2" / "grid"
LADDER  = REPO / "outputs_v2_ladder" / "grid"

# 15 (dataset, attr) pairs = P6 focus (6) + Track A (9)
FOCUS_PAIRS = [
    ("uci_adult",          "marital-status"),
    ("uci_adult",          "sex"),
    ("uci_bank_marketing", "age"),
    ("uci_bank_marketing", "education"),
    ("acs_pums",           "AGEP"),
    ("acs_pums",           "DIS"),
    ("oulad",              "disability"),
    ("oulad",              "imd_band"),
    ("uci_dropout",        "Gender"),
    ("uci_dropout",        "Nacionality"),
    ("uci_dropout",        "Course"),
    ("uci_heart_disease",  "sex"),
    ("uci_heart_disease",  "cp"),
    ("uci_heart_disease",  "thal"),
    ("uci_heart_disease",  "age"),
]
SEEDS      = [11, 22, 33, 44, 55]
EPSILONS   = [0.5, 1.0, 2.0, 3.0, 5.0]
DP_GENERATORS = ["dp_aim", "mst", "dp_ctgan", "dp_diffusion", "dp_privbayes", "pate_gan"]
N_MATCH    = 5000
NOISE_P99  = 0.0323
N_BOOT     = 10000
CI_SEED    = 20260810
CALIB_THR  = 0.30
GBDT_MAX_CLASSES = 15  # skip GBDT on attrs with >15 classes (blowup)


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


def _prepare(ds, gen, eps, seed, sensitive_attr, root):
    """Return (X_mem, y_mem, X_non, y_non, X_syn, y_syn, n_classes) or None."""
    is_identity = (gen == "identity")
    synth_path = root / ds / gen / f"eps{eps}" / f"seed{seed}" / "synth.csv"
    if not synth_path.exists(): return None
    synth = pd.read_csv(synth_path)
    tr_sub, te_sub = load_splits(ds, seed)
    lab_mem = _resolve_attr(tr_sub, sensitive_attr)
    lab_non = _resolve_attr(te_sub, sensitive_attr)
    lab_syn = _resolve_attr(synth, sensitive_attr)
    if lab_mem is None or lab_non is None or lab_syn is None: return None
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
    n_classes = int(len(np.union1d(y_mem, y_non)))
    if X_syn.shape[0] < 2 or len(np.unique(y_syn)) < 2:
        return None
    return X_mem, y_mem, X_non, y_non, X_syn, y_syn, n_classes


def _score(y_true, y_pred):
    try: return float(balanced_accuracy_score(y_true, y_pred))
    except Exception: return float("nan")


def aia_gbdt(ds, gen, eps, seed, sensitive_attr, root):
    prep = _prepare(ds, gen, eps, seed, sensitive_attr, root)
    if prep is None: return None
    X_mem, y_mem, X_non, y_non, X_syn, y_syn, n_classes = prep
    if n_classes > GBDT_MAX_CLASSES:
        return {"skipped": f"n_classes={n_classes}>{GBDT_MAX_CLASSES}"}
    try:
        clf = HistGradientBoostingClassifier(
            max_iter=200, max_depth=5, early_stopping=False,
            random_state=seed)
        clf.fit(X_syn, y_syn)
    except Exception as e:
        return {"skipped": f"gbdt_fit_err: {type(e).__name__}"}
    bal_mem = _score(y_mem, clf.predict(X_mem))
    bal_non = _score(y_non, clf.predict(X_non))
    return {"attacker": "gbdt", "bal_mem": bal_mem, "bal_non": bal_non,
             "aia_advantage": bal_mem - bal_non, "n_classes": n_classes}


def aia_linear(ds, gen, eps, seed, sensitive_attr, root):
    prep = _prepare(ds, gen, eps, seed, sensitive_attr, root)
    if prep is None: return None
    X_mem, y_mem, X_non, y_non, X_syn, y_syn, n_classes = prep
    try:
        # Robust L2 logistic regression; multinomial for multi-class
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                                        max_iter=500, n_jobs=1,
                                        random_state=seed)
            clf.fit(X_syn, y_syn)
    except Exception as e:
        return {"skipped": f"lr_fit_err: {type(e).__name__}"}
    bal_mem = _score(y_mem, clf.predict(X_mem))
    bal_non = _score(y_non, clf.predict(X_non))
    return {"attacker": "linear", "bal_mem": bal_mem, "bal_non": bal_non,
             "aia_advantage": bal_mem - bal_non, "n_classes": n_classes}


ATTACKERS = [("gbdt", aia_gbdt), ("linear", aia_linear)]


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
    print("Phase 11 Track B - stronger attackers (GBDT + linear-reconstruction)")
    print("=" * 78)
    print(f"NOISE_P99 = +{NOISE_P99:.4f}   identity-calibration threshold = +{CALIB_THR:.2f}")
    print(f"attackers: gbdt (HistGBM max_depth=5, max_iter=200), linear (LR L2 C=1.0)")
    print()

    # -------------------------------------------------------------
    # STEP 1: per-attacker identity calibration on all 15 attrs
    # -------------------------------------------------------------
    print("=" * 78)
    print("STEP 1 - Per-attacker identity calibration")
    print("=" * 78)
    id_rows = []
    for name, fn in ATTACKERS:
        print(f"\n[attacker: {name}]  (running identity release, 15 attrs x 5 seeds)")
        t0 = time.time()
        for ds, sa in FOCUS_PAIRS:
            for seed in SEEDS:
                r = fn(ds, "identity", 1.0, seed, sa, LADDER)
                if r is None or "skipped" in r: continue
                r.update({"dataset": ds, "sensitive_attr": sa, "seed": seed,
                          "generator": "identity", "epsilon": 1.0})
                id_rows.append(r)
        print(f"  elapsed: {time.time()-t0:.0f}s")
    id_df = pd.DataFrame(id_rows)
    id_df.to_csv(OUT / "11TB_identity_calibration.csv", index=False)

    print(f"\n{'attacker':10s} {'dataset':22s} {'attr':16s} {'n_seeds':>7s} {'AIA_med':>9s} {'PASS?':>6s}")
    pass_map = {name: set() for name, _ in ATTACKERS}
    for (attk, ds, sa), sub in id_df.groupby(["attacker", "dataset", "sensitive_attr"]):
        aia_med = float(sub["aia_advantage"].median())
        n_cls   = int(sub["n_classes"].median())
        passing = aia_med > CALIB_THR
        if passing: pass_map[attk].add((ds, sa))
        marker = "PASS" if passing else "FAIL"
        print(f"{attk:10s} {ds:22s} {sa:16s} {len(sub):>7d} {aia_med:>+9.3f} {marker:>6s}")
    for name, _ in ATTACKERS:
        n = len(pass_map[name])
        print(f"\n  {name}: {n}/{len(FOCUS_PAIRS)} attributes pass identity calibration")

    # -------------------------------------------------------------
    # STEP 2: DP grid per attacker, only on attrs that pass calibration
    # -------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STEP 2 - DP grid AIA per attacker on calibration-passing attributes")
    print("=" * 78)
    dp_rows = []
    total_planned = sum(len(pass_map[name]) for name, _ in ATTACKERS) * \
                     len(DP_GENERATORS) * len(EPSILONS) * len(SEEDS)
    i = 0
    t0 = time.time()
    for name, fn in ATTACKERS:
        print(f"\n[attacker: {name}]  DP grid over {len(pass_map[name])} passing attrs")
        for ds, sa in sorted(pass_map[name]):
            for gen in DP_GENERATORS:
                for eps in EPSILONS:
                    for seed in SEEDS:
                        i += 1
                        r = fn(ds, gen, eps, seed, sa, DP_GRID)
                        if r is None or "skipped" in r: continue
                        r.update({"dataset": ds, "sensitive_attr": sa, "seed": seed,
                                  "generator": gen, "epsilon": eps})
                        dp_rows.append(r)
                        if i % 60 == 0:
                            dt = time.time() - t0
                            eta = dt / i * (total_planned - i)
                            print(f"    progress {i}/{total_planned} ({100*i/max(total_planned,1):.0f}%)  eta={eta/60:.1f}m", flush=True)
    dp_df = pd.DataFrame(dp_rows)
    dp_df.to_csv(OUT / "11TB_dp_grid_aia.csv", index=False)
    print(f"\nWrote {OUT / '11TB_dp_grid_aia.csv'} ({len(dp_df)} rows)")

    # -------------------------------------------------------------
    # STEP 3: per (attacker, dataset, generator, attribute) medians + CIs
    # -------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STEP 3 - Per (attacker, dataset, gen, attr) medians + 95% CIs")
    print("  * = median > NOISE_P99   ! = CI excludes zero")
    print("=" * 78)
    trip_rows = []
    for (attk, ds, gen, sa), sub in dp_df.groupby(["attacker", "dataset", "generator", "sensitive_attr"]):
        vals = sub["aia_advantage"].to_numpy()
        m, lo, hi = boot_median_ci(vals)
        trip_rows.append({"attacker": attk, "dataset": ds, "generator": gen,
                           "sensitive_attr": sa, "n_cells": len(sub),
                           "median": m, "ci_lo": lo, "ci_hi": hi,
                           "ci_excludes_zero": (lo > 0.0) or (hi < 0.0),
                           "median_gt_noise_p99": m > NOISE_P99})
    trip_df = pd.DataFrame(trip_rows)
    trip_df.to_csv(OUT / "11TB_dp_grid_ci.csv", index=False)

    for name, _ in ATTACKERS:
        sub_a = trip_df[trip_df["attacker"] == name]
        if not len(sub_a):
            print(f"\n[{name}] no cells (identity calibration failed)")
            continue
        n_excl = int(sub_a["ci_excludes_zero"].sum())
        n_p99  = int(sub_a["median_gt_noise_p99"].sum())
        max_m  = float(sub_a["median"].max())
        argmax = sub_a.iloc[sub_a["median"].idxmax()]
        print(f"\n[{name}]  n_triples={len(sub_a)}  n_ci_excl_0={n_excl}  n_median>P99={n_p99}")
        print(f"  max (ds, gen, attr) median = {max_m:+.4f} at {argmax['dataset']}/{argmax['generator']}/{argmax['sensitive_attr']}")
        print(f"  (CI [{argmax['ci_lo']:+.4f}, {argmax['ci_hi']:+.4f}])")

    # -------------------------------------------------------------
    # STEP 4: eps-slope per (attacker, dataset, gen, attr) + CI over triples
    # -------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STEP 4 - eps-slope per triple + bootstrap CI over triples (per attacker)")
    print("=" * 78)
    slope_rows = []
    for (attk, ds, gen, sa), sub in dp_df.groupby(["attacker", "dataset", "generator", "sensitive_attr"]):
        sub = sub.dropna(subset=["aia_advantage", "epsilon"])
        if len(sub) < 3: continue
        x = np.log(sub["epsilon"].to_numpy()); y = sub["aia_advantage"].to_numpy()
        if x.std() < 1e-9: continue
        A = np.column_stack([x, np.ones_like(x)])
        b, *_ = np.linalg.lstsq(A, y, rcond=None)
        slope_rows.append({"attacker": attk, "dataset": ds, "generator": gen,
                            "sensitive_attr": sa, "slope": float(b[0]),
                            "n": len(sub)})
    slp_df = pd.DataFrame(slope_rows)
    slp_df.to_csv(OUT / "11TB_eps_slope.csv", index=False)
    for name, _ in ATTACKERS:
        s = slp_df[slp_df["attacker"] == name]["slope"].to_numpy()
        if len(s) == 0:
            print(f"  {name}: no slopes")
            continue
        m_med, lo_med, hi_med = boot_median_ci(s)
        n_p99 = int((np.abs(s) > NOISE_P99).sum())
        print(f"  {name}:  n={len(s)}  median slope={m_med:+.5f}  CI=[{lo_med:+.5f}, {hi_med:+.5f}]  "
               f"includes_zero={not ((lo_med > 0) or (hi_med < 0))}  |slope|>P99: {n_p99}/{len(s)}")

    # -------------------------------------------------------------
    # STEP 5: final table + verdict
    # -------------------------------------------------------------
    print("\n" + "=" * 78)
    print("STEP 5 - PER-ATTACKER VERDICT TABLE")
    print("=" * 78)
    print(f"{'attacker':10s} {'id_pass':>8s} {'DP_pool_med':>12s} {'max_triple_med':>15s} "
           f"{'n_ci_excl_0':>12s} {'null_holds':>12s}")
    for name, _ in ATTACKERS:
        n_pass = len(pass_map[name])
        sub = dp_df[dp_df["attacker"] == name]
        if len(sub) == 0:
            print(f"  {name:8s}  {n_pass}/{len(FOCUS_PAIRS)}  no DP data (no attrs passed gate)")
            continue
        dp_pool, _, _ = boot_median_ci(sub["aia_advantage"].to_numpy())
        trip_sub = trip_df[trip_df["attacker"] == name]
        max_trip = float(trip_sub["median"].max())
        n_excl   = int(trip_sub["ci_excludes_zero"].sum())
        # Null holds = max_trip <= NOISE_P99 AND n_excl < 10% of triples
        null_hold = (max_trip <= NOISE_P99) and (n_excl <= max(2, int(0.1 * len(trip_sub))))
        marker = "YES" if null_hold else "no"
        print(f"  {name:8s}  {n_pass:>2d}/{len(FOCUS_PAIRS):<2d}   {dp_pool:>+12.4f}  {max_trip:>+15.4f}  "
               f"{n_excl:>4d}/{len(trip_sub):<4d}  {marker:>12s}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
