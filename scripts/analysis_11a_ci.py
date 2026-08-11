"""Phase 11A - Bootstrap confidence intervals on every reported point estimate.

Percentile bootstrap: N_BOOT=10000 resamples of the underlying independent
unit (per-cell rows for grid medians, per-triple rows for eps-slope, etc.).
Fixed seed CI_SEED=20260810 for reproducibility.

Reports:
  11A.1 - DP-grid AIA median per (generator, attr) with CIs
  11A.2 - identity + nonprivate ladder calibration CIs per attribute
  11A.3 - pooled headline CIs (identity pooled, DP pooled, etc.)
  11A.4 - eps-slope median + mean|slope| CIs (over 36 triples)
  11A.5 - detection-floor lower-CI bound vs NOISE_P99
  11A.6 - F_tv correlation Spearman rho CIs

No ASCII-outside-cp1252 characters in prints.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
OUT  = REPO / "outputs_v2" / "exhibits_8b"

N_BOOT    = 10000
CI_SEED   = 20260810
NOISE_P99 = 0.0323


def boot_median_ci(arr, n_boot=N_BOOT, seed=CI_SEED):
    """Percentile bootstrap CI of the median."""
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0: return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.median(a[idx], axis=1)
    return float(np.median(a)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def boot_mean_ci(arr, n_boot=N_BOOT, seed=CI_SEED):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0: return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(a[idx], axis=1)
    return float(np.mean(a)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def boot_spearman_ci(x, y, n_boot=N_BOOT, seed=CI_SEED):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]; y = y[mask]
    if len(x) < 3: return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        r, _ = spearmanr(x[idx[i]], y[idx[i]])
        boots[i] = r if np.isfinite(r) else 0.0
    point, _ = spearmanr(x, y)
    return float(point), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), n


def main():
    print("=" * 78)
    print("Phase 11A - Bootstrap confidence intervals")
    print("=" * 78)
    print(f"N_BOOT = {N_BOOT}   CI_SEED = {CI_SEED}   NOISE_P99 = +{NOISE_P99:.4f}")
    print()

    # ---------- 11A.1 DP grid AIA per (generator, attribute) ----------
    print("=" * 78)
    print("11A.1 - DP grid AIA per (generator, attribute), median + 95% CI")
    print("=" * 78)
    dp = pd.read_csv(OUT / "10E_dp_grid_aia.csv")
    rows = []
    for (gen, attr), sub in dp.groupby(["generator", "sensitive_attr"]):
        m, lo, hi = boot_median_ci(sub["aia_advantage"].to_numpy())
        excludes_zero = (lo > 0.0) or (hi < 0.0)
        rows.append({"generator": gen, "sensitive_attr": attr, "n_cells": len(sub),
                      "median": m, "ci_lo": lo, "ci_hi": hi,
                      "ci_excludes_zero": excludes_zero,
                      "median_gt_noise_p99": m > NOISE_P99,
                      "ci_lo_gt_noise_p99": lo > NOISE_P99})
    dp_ci = pd.DataFrame(rows)
    dp_ci.to_csv(OUT / "11A_dp_grid_aia_ci.csv", index=False)
    n_excludes = int(dp_ci["ci_excludes_zero"].sum())
    n_total = len(dp_ci)
    n_ci_lo_above_p99 = int(dp_ci["ci_lo_gt_noise_p99"].sum())
    print(f"{'generator':14s} {'attr':16s} {'n':>4s} {'median':>10s} {'CI_lo':>10s} {'CI_hi':>10s} {'excl_0':>7s} {'CI_lo>P99':>10s}")
    for _, r in dp_ci.iterrows():
        print(f"{r['generator']:14s} {r['sensitive_attr']:16s} {int(r['n_cells']):>4d} "
              f"{r['median']:>+10.4f} {r['ci_lo']:>+10.4f} {r['ci_hi']:>+10.4f} "
              f"{'YES' if r['ci_excludes_zero'] else 'no':>7s} "
              f"{'YES' if r['ci_lo_gt_noise_p99'] else 'no':>10s}")
    print(f"\nSummary: {n_excludes}/{n_total} DP-grid (gen, attr) CIs exclude zero")
    print(f"         {n_ci_lo_above_p99}/{n_total} DP-grid (gen, attr) CIs have lo > NOISE_P99")
    largest = dp_ci.iloc[dp_ci["median"].abs().idxmax()]
    print(f"Largest |median|: {largest['generator']} x {largest['sensitive_attr']} = "
           f"{largest['median']:+.4f}  CI=[{largest['ci_lo']:+.4f}, {largest['ci_hi']:+.4f}]")

    # ---------- 11A.2 Identity + non-private calibration ----------
    print("\n" + "=" * 78)
    print("11A.2 - Calibration ladder per attribute (identity + nonprivate), CIs")
    print("=" * 78)
    cal = pd.read_csv(OUT / "10E_calibration_ladder.csv")
    rows = []
    print(f"{'generator':22s} {'attr':16s} {'n':>4s} {'median':>10s} {'CI_lo':>10s} {'CI_hi':>10s} {'excl_0':>7s}")
    for (gen, attr), sub in cal.groupby(["generator", "sensitive_attr"]):
        m, lo, hi = boot_median_ci(sub["aia_advantage"].to_numpy())
        excludes_zero = (lo > 0.0) or (hi < 0.0)
        rows.append({"generator": gen, "sensitive_attr": attr, "n_cells": len(sub),
                      "median": m, "ci_lo": lo, "ci_hi": hi,
                      "ci_excludes_zero": excludes_zero})
        print(f"{gen:22s} {attr:16s} {len(sub):>4d} "
              f"{m:>+10.4f} {lo:>+10.4f} {hi:>+10.4f} "
              f"{'YES' if excludes_zero else 'no':>7s}")
    cal_ci = pd.DataFrame(rows)
    cal_ci.to_csv(OUT / "11A_calibration_ci.csv", index=False)
    id_excl = int(cal_ci[cal_ci["generator"]=="identity"]["ci_excludes_zero"].sum())
    id_n    = int((cal_ci["generator"]=="identity").sum())
    print(f"\nIdentity: {id_excl}/{id_n} CIs exclude zero (should be all of them)")

    # ---------- 11A.3 Pooled headlines ----------
    print("\n" + "=" * 78)
    print("11A.3 - Pooled headline CIs")
    print("=" * 78)
    id_pool = cal[cal["generator"] == "identity"]["aia_advantage"].to_numpy()
    np_ctgan_pool = cal[cal["generator"] == "nonprivate_ctgan"]["aia_advantage"].to_numpy()
    np_marg_pool  = cal[cal["generator"] == "nonprivate_marginal"]["aia_advantage"].to_numpy()
    dp_pool       = dp["aia_advantage"].to_numpy()

    for label, arr in [
        ("identity pooled median",           id_pool),
        ("nonprivate_ctgan pooled median",   np_ctgan_pool),
        ("nonprivate_marginal pooled median", np_marg_pool),
        ("DP grid pooled median",            dp_pool),
    ]:
        m, lo, hi = boot_median_ci(arr)
        excl0 = (lo > 0.0) or (hi < 0.0)
        print(f"  {label:36s} n={len(arr):4d}  median={m:>+.4f}  "
               f"CI=[{lo:>+.4f}, {hi:>+.4f}]  excludes_zero={excl0}")

    # ---------- 11A.4 eps-slope ----------
    print("\n" + "=" * 78)
    print("11A.4 - eps-slope CIs (36 triples)")
    print("=" * 78)
    sl = pd.read_csv(OUT / "10E4_eps_slope_on_aia.csv")
    slopes = sl["slope"].to_numpy()
    m_med, lo_med, hi_med = boot_median_ci(slopes)
    m_abs, lo_abs, hi_abs = boot_mean_ci(np.abs(slopes))
    print(f"  median slope    :  point={m_med:+.5f}  CI=[{lo_med:+.5f}, {hi_med:+.5f}]  includes_zero={not ((lo_med > 0) or (hi_med < 0))}")
    print(f"  mean |slope|    :  point={m_abs:+.5f}  CI=[{lo_abs:+.5f}, {hi_abs:+.5f}]")
    n_slopes_gt_p99 = int((np.abs(slopes) > NOISE_P99).sum())
    print(f"  slopes with |slope| > NOISE_P99: {n_slopes_gt_p99}/{len(slopes)}")

    # ---------- 11A.5 Detection floor robustness ----------
    print("\n" + "=" * 78)
    print("11A.5 - Detection-floor CI at attribute's floor p")
    print("=" * 78)
    df10f = pd.read_csv(OUT / "10F_detection_floor.csv")
    # Per (dataset, base_generator, sensitive_attr): find the smallest p whose
    # median AIA > NOISE_P99 (the same procedure the 10F headline uses).
    rows = []
    for (ds, bg, sa), sub in df10f.groupby(["dataset","base_generator","sensitive_attr"]):
        by_p = sub.groupby("leak_fraction")["aia_advantage"].median().sort_index()
        floor_p = None
        for p_val, med in by_p.items():
            if med > NOISE_P99:
                floor_p = p_val; break
        if floor_p is None:
            rows.append({"dataset":ds, "base_generator":bg, "sensitive_attr":sa,
                          "floor_p": None, "n_seed": 0,
                          "median_at_floor": float("nan"),
                          "ci_lo_at_floor": float("nan"),
                          "ci_hi_at_floor": float("nan"),
                          "ci_lo_gt_noise_p99": False, "survived": False})
            continue
        # Bootstrap seed-level values at the floor p
        vals = sub[sub["leak_fraction"] == floor_p]["aia_advantage"].to_numpy()
        m, lo, hi = boot_median_ci(vals)
        surv = lo > NOISE_P99
        rows.append({"dataset":ds, "base_generator":bg, "sensitive_attr":sa,
                      "floor_p": floor_p, "n_seed": len(vals),
                      "median_at_floor": m, "ci_lo_at_floor": lo,
                      "ci_hi_at_floor": hi,
                      "ci_lo_gt_noise_p99": bool(surv),
                      "survived": bool(surv)})
    fl_ci = pd.DataFrame(rows)
    fl_ci.to_csv(OUT / "11A_detection_floor_ci.csv", index=False)
    print(f"{'dataset':22s} {'base_gen':22s} {'attr':16s} {'floor_p':>7s} {'n':>3s} "
           f"{'median':>10s} {'CI_lo':>10s} {'CI_hi':>10s} {'lo>P99?':>8s}")
    for _, r in fl_ci.iterrows():
        fp = f"{r['floor_p']*100:.1f}%" if r['floor_p'] is not None and not pd.isna(r['floor_p']) else "n/a"
        print(f"{r['dataset']:22s} {r['base_generator']:22s} {r['sensitive_attr']:16s} "
               f"{fp:>7s} {int(r['n_seed']):>3d} "
               f"{r['median_at_floor']:>+10.4f} {r['ci_lo_at_floor']:>+10.4f} {r['ci_hi_at_floor']:>+10.4f} "
               f"{'YES' if r['survived'] else 'no':>8s}")
    n_surv = int(fl_ci["survived"].sum())
    print(f"\n{n_surv}/{len(fl_ci)} attribute floors survive with CI_lo > NOISE_P99")

    # ---------- 11A.6 F_tv correlation ----------
    print("\n" + "=" * 78)
    print("11A.6 - F_tv -> AIA_advantage Spearman rho CI")
    print("=" * 78)
    ftv_path = OUT / "8C_f_tv_all_cells.csv"
    if not ftv_path.exists():
        print("F_tv CSV not present - skipped.")
    else:
        ftv = pd.read_csv(ftv_path)
        joined = dp.merge(ftv, on=["dataset","generator","epsilon","seed","sensitive_attr"], how="left")
        joined = joined.dropna(subset=["F_tv","aia_advantage"])
        # AIM-only
        aim = joined[joined["generator"] == "dp_aim"]
        r_aim, lo_a, hi_a, n_a = boot_spearman_ci(aim["F_tv"].to_numpy(), aim["aia_advantage"].to_numpy())
        # Overall
        r_all, lo_all, hi_all, n_all = boot_spearman_ci(joined["F_tv"].to_numpy(), joined["aia_advantage"].to_numpy())
        print(f"  AIM-only  (n={n_a}):  rho={r_aim:+.4f}  CI=[{lo_a:+.4f}, {hi_a:+.4f}]  "
               f"includes_zero={not ((lo_a > 0) or (hi_a < 0))}")
        print(f"  Overall   (n={n_all}):  rho={r_all:+.4f}  CI=[{lo_all:+.4f}, {hi_all:+.4f}]  "
               f"includes_zero={not ((lo_all > 0) or (hi_all < 0))}")

    # ---------- Summary ----------
    print("\n" + "=" * 78)
    print("11A SUMMARY")
    print("=" * 78)
    print(f"DP grid (gen x attr) CIs that exclude zero:  {n_excludes}/{n_total}")
    print(f"DP grid (gen x attr) CIs above NOISE_P99:    {n_ci_lo_above_p99}/{n_total}")
    print(f"Identity calibration CIs excluding zero:     {id_excl}/{id_n}")
    print(f"eps-slope median CI includes zero:           {not ((lo_med > 0) or (hi_med < 0))}")
    print(f"Detection floors surviving at their CI_lo:   {n_surv}/{len(fl_ci)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
