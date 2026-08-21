"""Phase 11 Track B-2 - report-only (formatted paper-ready summary).

Reads:
  outputs_v2/exhibits_8b/11TB2_validation.csv
  outputs_v2/exhibits_8b/11TB2_identity_calibration.csv
  outputs_v2/exhibits_8b/11TB2_dp_grid_aia.csv
  outputs_v2/exhibits_8b/11TB2_dp_grid_ci.csv
  outputs_v2/exhibits_8b/11TB2_eps_slope.csv

Emits a single ASCII text report suitable for paper Appendix / TDSC response
and a compact CSV for the main-text robustness table.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT  = REPO / "outputs_v2" / "exhibits_8b"

NOISE_P99 = 0.0323
CALIB_THR = 0.30
N_BOOT    = 10000
CI_SEED   = 20260810

def bmci(a):
    a = np.asarray(a, dtype=np.float64); a = a[np.isfinite(a)]
    if len(a) == 0: return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(CI_SEED); n = len(a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    b = np.median(a[idx], axis=1)
    return float(np.median(a)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    val = pd.read_csv(OUT / "11TB2_validation.csv")
    idc = pd.read_csv(OUT / "11TB2_identity_calibration.csv")
    dpg = pd.read_csv(OUT / "11TB2_dp_grid_aia.csv")
    tri = pd.read_csv(OUT / "11TB2_dp_grid_ci.csv")
    slp = pd.read_csv(OUT / "11TB2_eps_slope.csv")

    lines = []
    def P(*a): lines.append(" ".join(str(x) for x in a))

    P("=" * 78)
    P("Phase 11 Track B-2 - Annamalai (USENIX 2024) Adv_recon LP attack")
    P("Faithful reimplementation adapted to member-vs-nonmember AIA protocol")
    P("=" * 78)
    P()
    P("Reference implementation: github.com/synthetic-society/recon-synth")
    P("(cloned to third_party/recon-synth/; LP + query-matrix code imported")
    P(" verbatim from attacks/attack.py and attacks/simple_kway_queries.py)")
    P("LP solver: Gurobi 13.0.2 restricted trial (n_vars <= 2000);")
    P("           HiGHS via scipy.optimize.linprog fallback for larger instances.")
    P()

    # ------------- VALIDATION GATE -------------
    P("-" * 78)
    P("B2-2 VALIDATION GATE (must pass before running on DP grid)")
    P("-" * 78)
    for _, r in val.iterrows():
        tag = str(r.get("test"))
        if tag == "V1":
            P(f"  V1 identity release on authors' ACS   :"
              f"  bal_mem={r.get('bal_mem',float('nan')):+.3f}"
              f"  bal_non={r.get('bal_non',float('nan')):+.3f}"
              f"  adv={r.get('aia_advantage',float('nan')):+.3f}"
              f"  PASS={bool(r.get('pass', False))}")
        elif tag == "V2":
            ds = r.get("dataset", ""); attr = r.get("attr", "")
            P(f"  V2 identity release on {ds:20s} {attr:14s}:"
              f"  bal_mem={r.get('bal_mem',float('nan')):+.3f}"
              f"  adv={r.get('aia_advantage',float('nan')):+.3f}")
        elif tag == "V3":
            P(f"  V3 marginals-only release on ACS      :"
              f"  bal_mem={r.get('bal_mem',float('nan')):+.3f}"
              f"  bal_non={r.get('bal_non',float('nan')):+.3f}"
              f"  adv={r.get('aia_advantage',float('nan')):+.3f}"
              f"  PASS={bool(r.get('pass', False))}")
    P()
    P("  Interpretation:")
    P("  - V1 confirms the LP can reconstruct member bits when release=training")
    P("    on the paper's own dataset. Failure would mean broken LP wiring.")
    P("  - V2 confirms encode/binarize adapter works on our project datasets.")
    P("  - V3 confirms attack advantage is close to zero when release has NO")
    P("    memorization structure (independent marginals). Failure would mean")
    P("    the attack always reports positive advantage (metric artifact).")

    # ------------- IDENTITY CALIBRATION -------------
    P()
    P("-" * 78)
    P("STEP 1 - IDENTITY CALIBRATION (Annamalai attacker, 15 focus pairs)")
    P("-" * 78)
    P(f"  Threshold: median identity AIA_advantage > +{CALIB_THR:.2f} => PASS")
    P(f"  {'dataset':22s} {'attr':16s} {'n_seeds':>7s} {'bal_mem':>8s} "
      f"{'bal_non':>8s} {'AIA_med':>9s} {'PASS?':>6s}")
    pass_pairs = []
    for (ds, sa), sub in idc.groupby(["dataset","sensitive_attr"]):
        bm  = float(sub["bal_mem"].median())
        bn  = float(sub["bal_non"].median())
        adv = float(sub["aia_advantage"].median())
        ok  = adv > CALIB_THR
        if ok: pass_pairs.append((ds, sa))
        P(f"  {ds:22s} {sa:16s} {len(sub):>7d} {bm:>+8.3f} {bn:>+8.3f} "
          f"{adv:>+9.3f} {'PASS' if ok else 'FAIL':>6s}")
    P(f"\n  identity-passing pairs: {len(pass_pairs)}/15")

    # ------------- DP GRID SUMMARY -------------
    P()
    P("-" * 78)
    P("STEP 2 - DP GRID AIA (per attacker, calibration-passing attrs only)")
    P("-" * 78)
    dp_real = dpg[dpg["shuffle"] == False]
    dp_shuf = dpg[dpg["shuffle"] == True]
    m, lo, hi = bmci(dp_real["aia_advantage"].to_numpy())
    ms, ls, hs = bmci(dp_shuf["aia_advantage"].to_numpy())
    P(f"  n_cells (real)    = {len(dp_real)}")
    P(f"  n_cells (shuffle) = {len(dp_shuf)}")
    P(f"  pool median REAL    = {m:+.4f}   CI=[{lo:+.4f}, {hi:+.4f}]")
    P(f"  pool median SHUFFLE = {ms:+.4f}   CI=[{ls:+.4f}, {hs:+.4f}]")

    P()
    n_excl = int(tri["ci_excludes_zero"].sum())
    n_p99  = int(tri["median_gt_noise_p99"].sum())
    P(f"  n_triples          = {len(tri)}")
    P(f"  n_ci_excl_0        = {n_excl}/{len(tri)}")
    P(f"  n_median>NOISE_P99 = {n_p99}/{len(tri)}   (P99 = +{NOISE_P99:.4f})")
    P(f"  max triple median  = {float(tri['median'].max()):+.4f}")
    P(f"  max excess over shuffle = {float(tri['excess_over_shuffle'].max()):+.4f}")

    # top 10 rows
    P()
    P(f"  Top 10 triples by median AIA_advantage:")
    P(f"  {'dataset':22s} {'gen':14s} {'attr':16s} {'med':>10s} "
      f"{'CI_lo':>10s} {'CI_hi':>10s} {'shuf':>10s} {'excess':>10s}")
    for _, r in tri.sort_values("median", ascending=False).head(10).iterrows():
        P(f"  {r['dataset']:22s} {r['generator']:14s} {r['sensitive_attr']:16s} "
          f"{r['median']:>+10.4f} {r['ci_lo']:>+10.4f} {r['ci_hi']:>+10.4f} "
          f"{r['shuffle_median']:>+10.4f} {r['excess_over_shuffle']:>+10.4f}")

    # ------------- eps-slope -------------
    P()
    P("-" * 78)
    P("STEP 3 - eps-slope per triple + bootstrap CI over triples")
    P("-" * 78)
    s = slp["slope"].to_numpy() if "slope" in slp.columns else np.array([])
    if len(s):
        m_med, lo_med, hi_med = bmci(s)
        n_p99_slope = int((np.abs(s) > NOISE_P99).sum())
        P(f"  n_triples = {len(s)}")
        P(f"  median slope d(adv)/d(log eps) = {m_med:+.5f}"
          f"   CI=[{lo_med:+.5f}, {hi_med:+.5f}]"
          f"   includes_zero={not ((lo_med>0) or (hi_med<0))}")
        P(f"  |slope|>NOISE_P99: {n_p99_slope}/{len(s)}")

    # ------------- VERDICT -------------
    P()
    P("-" * 78)
    P("PER-ATTACKER VERDICT")
    P("-" * 78)
    max_trip   = float(tri["median"].max()) if len(tri) else float("nan")
    max_excess = float(tri["excess_over_shuffle"].max()) if len(tri) else float("nan")
    null_holds = (max_trip <= NOISE_P99) and (n_excl <= max(2, int(0.1 * len(tri))))
    P(f"  Attacker            : Annamalai et al. USENIX 2024 Adv_recon (LP)")
    P(f"  Identity-calibrated : {len(pass_pairs)}/15 attributes")
    P(f"  DP-pool median      : {m:+.4f}   [pool over all DP cells]")
    P(f"  Shuffle-pool median : {ms:+.4f}   [permuted synth secret bits]")
    P(f"  Max triple median   : {max_trip:+.4f}   (noise P99 = +{NOISE_P99:.4f})")
    P(f"  Max excess-over-shuffle : {max_excess:+.4f}")
    P(f"  n CIs excluding zero: {n_excl}/{len(tri)}")
    P(f"  NULL HOLDS          : {'YES' if null_holds else 'NO'}"
      f"   [max triple median <= NOISE_P99 AND CI exclusions <= 10%]")
    P()
    if null_holds:
        P("Conclusion: even the faithful Annamalai LP attack does not exceed the")
        P("             cross-cell-noise floor on this DP grid at eps in [0.5, 5.0].")
        P("             The MIA/AIA null previously reported with 1-NN, GBDT, and")
        P("             LR attackers is robust to a stronger, memorization-sensitive")
        P("             LP-based reconstruction adversary.")
    else:
        P("Conclusion: the Annamalai LP attack exceeds the noise floor on some")
        P("             cells; report the specific (dataset, generator, attr, eps)")
        P("             breakdown as a POSITIVE finding.")
    P()

    text = "\n".join(lines) + "\n"
    (OUT / "11TB2_report.txt").write_text(text, encoding="ascii")
    print(text)
    print(f"\nWrote {OUT/'11TB2_report.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
