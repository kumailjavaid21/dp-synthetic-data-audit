"""Phase 11 Track B - reporting-only step (fixes idxmax->loc bug).

Reads:
  outputs_v2/exhibits_8b/11TB_identity_calibration.csv
  outputs_v2/exhibits_8b/11TB_dp_grid_aia.csv

Rewrites steps 3-5 of the main Track B analysis without re-running the
attackers. No non-ASCII in prints.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT  = REPO / "outputs_v2" / "exhibits_8b"

NOISE_P99  = 0.0323
N_BOOT     = 10000
CI_SEED    = 20260810
CALIB_THR  = 0.30
EPSILONS   = [0.5, 1.0, 2.0, 3.0, 5.0]


def boot_median_ci(arr, n_boot=N_BOOT, seed=CI_SEED):
    a = np.asarray(arr, dtype=np.float64); a = a[np.isfinite(a)]
    if len(a) == 0: return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.median(a[idx], axis=1)
    return float(np.median(a)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    id_df = pd.read_csv(OUT / "11TB_identity_calibration.csv")
    dp_df = pd.read_csv(OUT / "11TB_dp_grid_aia.csv")
    print("=" * 78)
    print("Phase 11 Track B - report-only (steps 3-5)")
    print("=" * 78)
    print(f"identity rows: {len(id_df)}   DP grid rows: {len(dp_df)}")
    print(f"NOISE_P99 = +{NOISE_P99:.4f}   CALIB_THR = +{CALIB_THR:.2f}")

    # Attackers actually present
    attackers = sorted(dp_df["attacker"].unique().tolist())
    print(f"Attackers: {attackers}")

    # Pass map (from identity calibration)
    pass_map = {}
    for attk, sub in id_df.groupby("attacker"):
        passing = []
        for (ds, sa), s2 in sub.groupby(["dataset","sensitive_attr"]):
            if float(s2["aia_advantage"].median()) > CALIB_THR:
                passing.append((ds, sa))
        pass_map[attk] = passing

    # ------------- STEP 3: per (attacker, dataset, generator, attribute) CIs -------------
    print("\n" + "=" * 78)
    print("STEP 3 - Per (attacker, dataset, gen, attr) medians + 95% CIs")
    print("=" * 78)
    trip_rows = []
    for (attk, ds, gen, sa), sub in dp_df.groupby(["attacker","dataset","generator","sensitive_attr"]):
        vals = sub["aia_advantage"].to_numpy()
        m, lo, hi = boot_median_ci(vals)
        trip_rows.append({"attacker": attk, "dataset": ds, "generator": gen,
                           "sensitive_attr": sa, "n_cells": len(sub),
                           "median": m, "ci_lo": lo, "ci_hi": hi,
                           "ci_excludes_zero": (lo > 0.0) or (hi < 0.0),
                           "median_gt_noise_p99": m > NOISE_P99})
    trip_df = pd.DataFrame(trip_rows)
    trip_df.to_csv(OUT / "11TB_dp_grid_ci.csv", index=False)

    for name in attackers:
        sub_a = trip_df[trip_df["attacker"] == name].reset_index(drop=True)
        if not len(sub_a):
            print(f"\n[{name}] no cells (identity calibration failed)")
            continue
        n_excl = int(sub_a["ci_excludes_zero"].sum())
        n_p99  = int(sub_a["median_gt_noise_p99"].sum())
        # fix idxmax to work on reset-indexed frame
        argmax_pos = int(sub_a["median"].idxmax())
        argmax = sub_a.iloc[argmax_pos]
        print(f"\n[{name}]  n_triples={len(sub_a)}  n_ci_excl_0={n_excl}  n_median>P99={n_p99}")
        print(f"  max (ds, gen, attr) median = {argmax['median']:+.4f} at "
              f"{argmax['dataset']}/{argmax['generator']}/{argmax['sensitive_attr']}")
        print(f"  (CI [{argmax['ci_lo']:+.4f}, {argmax['ci_hi']:+.4f}])")
        # Detail table
        print(f"  {'dataset':22s} {'generator':14s} {'attr':16s} {'n':>4s} {'median':>10s} {'CI_lo':>10s} {'CI_hi':>10s} {'flags':>6s}")
        for _, r in sub_a.sort_values("median", ascending=False).head(10).iterrows():
            flags = ("!" if r["ci_excludes_zero"] else " ") + ("*" if r["median_gt_noise_p99"] else " ")
            print(f"  {r['dataset']:22s} {r['generator']:14s} {r['sensitive_attr']:16s} "
                   f"{int(r['n_cells']):>4d} {r['median']:>+10.4f} "
                   f"{r['ci_lo']:>+10.4f} {r['ci_hi']:>+10.4f} {flags:>6s}")

    # ------------- STEP 4: eps-slope per triple -------------
    print("\n" + "=" * 78)
    print("STEP 4 - eps-slope per triple + bootstrap CI over triples")
    print("=" * 78)
    slope_rows = []
    for (attk, ds, gen, sa), sub in dp_df.groupby(["attacker","dataset","generator","sensitive_attr"]):
        sub = sub.dropna(subset=["aia_advantage","epsilon"])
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
    for name in attackers:
        s = slp_df[slp_df["attacker"] == name]["slope"].to_numpy()
        if len(s) == 0:
            print(f"  {name}: no slopes")
            continue
        m_med, lo_med, hi_med = boot_median_ci(s)
        n_p99 = int((np.abs(s) > NOISE_P99).sum())
        print(f"  {name}:  n={len(s):3d}  median slope={m_med:+.5f}  CI=[{lo_med:+.5f}, {hi_med:+.5f}]  "
               f"includes_zero={not ((lo_med > 0) or (hi_med < 0))}  |slope|>P99: {n_p99}/{len(s)}")

    # ------------- STEP 5: verdict table -------------
    print("\n" + "=" * 78)
    print("STEP 5 - PER-ATTACKER VERDICT TABLE")
    print("=" * 78)
    print(f"  {'attacker':10s} {'id_pass':>8s}  {'DP_pool_med':>12s}  {'max_triple_med':>15s}  "
           f"{'n_ci_excl_0':>12s}  {'null_holds':>12s}")
    for name in attackers:
        n_pass = len(pass_map.get(name, []))
        sub = dp_df[dp_df["attacker"] == name]
        if len(sub) == 0:
            print(f"  {name:10s}  {n_pass}/15  no DP data")
            continue
        dp_pool, _, _ = boot_median_ci(sub["aia_advantage"].to_numpy())
        trip_sub = trip_df[trip_df["attacker"] == name]
        max_trip = float(trip_sub["median"].max())
        n_excl   = int(trip_sub["ci_excludes_zero"].sum())
        null_hold = (max_trip <= NOISE_P99) and (n_excl <= max(2, int(0.1 * len(trip_sub))))
        marker = "YES" if null_hold else "no"
        print(f"  {name:10s}  {n_pass:>2d}/15    {dp_pool:>+12.4f}  {max_trip:>+15.4f}  "
               f"{n_excl:>4d}/{len(trip_sub):<4d}    {marker:>12s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
