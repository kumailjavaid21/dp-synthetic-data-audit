"""Phase 10E-4 — eps-slope + F_tv predictor on the corrected AIA metric.

Uses outputs_v2/exhibits_8b/10E_dp_grid_aia.csv (produced by analysis_10e --phase B).
Computes:
  1. eps-slope of AIA_advantage vs log(eps) per (dataset, generator, attr) — SPINE
  2. AIM-vs-legacy paired test on AIA
  3. F_tv -> AIA correlation (does the 10A pre-release diagnostic predict the
     corrected metric?)
  4. Comparison: AIA (privacy) vs 10D EXCESS (utility gap) vs raw synth_bal
     (population predictability)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs_v2" / "exhibits_8b"


def main() -> int:
    aia = pd.read_csv(OUT / "10E_dp_grid_aia.csv")
    ftv = pd.read_csv(OUT / "8C_f_tv_all_cells.csv")
    print("=" * 78)
    print("Phase 10E-4 — eps-slope + F_tv predictor on the corrected AIA metric")
    print("=" * 78)
    print(f"AIA rows: {len(aia)}  (from analysis_10e --phase B)")

    # -----------------------------------------------------------------
    # 1. eps-slope of AIA vs log(eps) per (dataset, generator, attr)
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("1. eps-slope of AIA_advantage vs log(eps) — SPINE calibration")
    print("=" * 78)
    slope_rows = []
    for (ds, gen, sa), sub in aia.groupby(["dataset","generator","sensitive_attr"]):
        sub = sub.dropna(subset=["aia_advantage","epsilon"])
        if len(sub) < 3: continue
        x = np.log(sub["epsilon"].to_numpy())
        y = sub["aia_advantage"].to_numpy()
        if x.std() < 1e-9: continue
        A = np.column_stack([x, np.ones_like(x)])
        b, *_ = np.linalg.lstsq(A, y, rcond=None)
        slope_rows.append({"dataset":ds, "generator":gen, "sensitive_attr":sa,
                            "slope":float(b[0]), "intercept":float(b[1]),
                            "n":len(sub),
                            "aia_med":float(sub["aia_advantage"].median()),
                            "aia_max":float(sub["aia_advantage"].max())})
    slopes = pd.DataFrame(slope_rows)
    slopes.to_csv(OUT / "10E4_eps_slope_on_aia.csv", index=False)
    print(f"n (dataset, generator, attr) triples: {len(slopes)}")
    print(f"  median AIA slope        :  {slopes['slope'].median():+.5f}")
    print(f"  mean AIA slope          :  {slopes['slope'].mean():+.5f}")
    print(f"  |mean| AIA slope        :  {slopes['slope'].abs().mean():.5f}")
    print(f"  frac |slope| > 0.01     :  {(slopes['slope'].abs()>0.01).mean():.2%}")
    print(f"  frac |slope| > 0.05     :  {(slopes['slope'].abs()>0.05).mean():.2%}")
    print(f"\nMax AIA median across all (dataset, gen, attr) triples: {slopes['aia_med'].max():+.4f}")
    print(f"Max AIA max    across all (dataset, gen, attr) triples: {slopes['aia_max'].max():+.4f}")

    # -----------------------------------------------------------------
    # 2. AIM-vs-legacy paired on AIA
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("2. AIM-vs-legacy on AIA (paired Mann-Whitney, one-sided AIM > legacy)")
    print("=" * 78)
    focus = aia[["dataset","sensitive_attr"]].drop_duplicates().values.tolist()
    aim = aia[aia["generator"]=="dp_aim"]
    for legacy in ("mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"):
        leg = aia[aia["generator"]==legacy]
        rows = []
        for ds, sa in focus:
            a = aim[(aim["dataset"]==ds) & (aim["sensitive_attr"]==sa)]["aia_advantage"].to_numpy()
            l = leg[(leg["dataset"]==ds) & (leg["sensitive_attr"]==sa)]["aia_advantage"].to_numpy()
            if len(a) < 3 or len(l) < 3: continue
            try:
                _, p = mannwhitneyu(a, l, alternative="greater")
            except ValueError:
                p = float("nan")
            rows.append({"dataset":ds, "sensitive_attr":sa,
                          "aim_med":float(np.median(a)), "legacy_med":float(np.median(l)),
                          "aim_n":len(a), "legacy_n":len(l), "p_MW":float(p)})
        rdf = pd.DataFrame(rows)
        n_sig = int((rdf["p_MW"] < 0.05).sum())
        n_tot = len(rdf)
        print(f"  vs {legacy:14s}: AIM > legacy at alpha=0.05 in {n_sig}/{n_tot} pairs")

    # -----------------------------------------------------------------
    # 3. F_tv -> AIA correlation
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("3. F_tv -> AIA_advantage — does the 10A diagnostic predict the corrected metric?")
    print("=" * 78)
    j = aia.merge(ftv, on=["dataset","generator","epsilon","seed","sensitive_attr"], how="left")
    j = j.dropna(subset=["F_tv","aia_advantage"])
    rho, p = spearmanr(j["F_tv"], j["aia_advantage"])
    print(f"  overall (n={len(j)}):  rho(F_tv, AIA_advantage) = {rho:+.3f}  p={p:.2e}")
    # For comparison: F_tv rho with the old (utility) metric was +0.508 (AIM-only)
    aim_j = j[j["generator"]=="dp_aim"]
    if len(aim_j) > 5:
        rho_a, p_a = spearmanr(aim_j["F_tv"], aim_j["aia_advantage"])
        print(f"  AIM-only (n={len(aim_j)}):  rho(F_tv, AIA_advantage) = {rho_a:+.3f}  p={p_a:.2e}")
    print("\nCONTRAST with prior metric:")
    print("  10D adv_majority_LCB_raw (utility signal): AIM-only F_tv rho = +0.508")
    print("  10E AIA_advantage (individual leakage):    AIM-only F_tv rho = <above>")
    if abs(rho_a) < 0.15:
        print("  --> F_tv does NOT predict individual attribute leakage.")
        print("      The 10A diagnostic predicts FIDELITY (population predictability),")
        print("      NOT PRIVACY. Relabel accordingly in the paper.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
