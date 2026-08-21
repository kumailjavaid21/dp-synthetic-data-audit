"""Phase 11 Track B-2 - DP grid with FAITHFUL Annamalai LP reconstruction.

Attacker: annamalai_recon (Adv_recon from Annamalai et al. USENIX 2024,
          adapted to member-vs-nonmember AIA in scripts/annamalai_recon.py).
Precondition: scripts/annamalai_validate.py must OVERALL == PASS.
              (Do not run this if validation FAILED - the null would then be
              attributable to a broken reimplementation, per user directive.)

Pipeline:
  Step 1  Identity-release calibration per (dataset, attr) with THIS attacker
          on all 15 focus pairs. Pass = median aia_advantage over seeds >= 0.30.
  Step 2  DP grid AIA on calibration-PASSING (dataset, attr) only, across the
          full 6 generators x 5 epsilons x 5 seeds.
  Step 3  Shuffle control per DP cell: rerun with permuted synth secrets;
          the difference gives a null-distribution reference.
  Step 4  Per-(dataset, gen, attr) medians + 95% CIs. Flag CIs excluding zero
          and medians exceeding NOISE_P99 (+0.0323).
  Step 5  eps-slope per triple + bootstrap CI over triples.
  Step 6  Per-attacker verdict.

ASCII only in all prints.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
from scripts.annamalai_recon import aia_annamalai, _HAS_GUROBI
from dp_tabaudit.datasets import get_dataset

OUT     = REPO / "outputs_v2" / "exhibits_8b"
OUT.mkdir(parents=True, exist_ok=True)
DP_GRID = REPO / "outputs_v2" / "grid"
LADDER  = REPO / "outputs_v2_ladder" / "grid"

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

# LP capacity: n=100 per side, k=3 marginals. On wide (one-hot) datasets the
# k-way query domain explodes (uci_adult -> ~85k queries), so we cap
# N_QUERIES per LP. With n=100 and Gurobi trial 2000-var limit, we need
# |Q_pos| <= 950. We ask for 1600 total queries -> ~800 positives.
N_SIDE       = 100
K_MARGINAL   = 3
ENCODE_BINS  = 4
N_QUERIES    = 900   # -> LP vars = 100 + 2*900 = 1900 <= Gurobi trial (2000)

NOISE_P99  = 0.0323
N_BOOT     = 10000
CI_SEED    = 20260810
CALIB_THR  = 0.30


_split_cache = {}
def load_splits(ds, seed, n_target):
    if ds not in _split_cache:
        d = get_dataset(ds)
        _split_cache[ds] = (d.load_train(), d.load_test())
    tr, te = _split_cache[ds]
    n = min(n_target, len(tr), len(te))
    return (tr.sample(n=n, random_state=seed).reset_index(drop=True),
             te.sample(n=n, random_state=seed).reset_index(drop=True))


def _resolve_attr(df, spec):
    if spec in df.columns:
        u = sorted(set(df[spec].astype(str).tolist()))
        y = np.asarray(pd.Categorical(df[spec].astype(str), categories=u).codes)
        return y, [spec]
    ohe = [c for c in df.columns if str(c).startswith(spec + "_")]
    if not ohe: return None
    y = df[ohe].astype(np.float32).to_numpy().argmax(axis=1).astype(np.int64)
    return y, ohe


def _prepare(ds, gen, eps, seed, sensitive_attr, root):
    is_identity = (gen == "identity")
    synth_path = root / ds / gen / f"eps{eps}" / f"seed{seed}" / "synth.csv"
    if not is_identity and not synth_path.exists(): return None
    tr_sub, te_sub = load_splits(ds, seed, N_SIDE)
    lab_mem = _resolve_attr(tr_sub, sensitive_attr)
    lab_non = _resolve_attr(te_sub, sensitive_attr)
    if lab_mem is None or lab_non is None: return None
    y_mem, drop_cols = lab_mem
    y_non, _         = lab_non
    common_cols = [c for c in tr_sub.columns
                    if c in te_sub.columns
                    and c not in drop_cols
                    and str(c).lower() not in {"target","target_bin","label","y"}]
    if not common_cols: return None
    X_mem = tr_sub[common_cols].astype(np.float32).to_numpy()
    X_non = te_sub[common_cols].astype(np.float32).to_numpy()
    if is_identity:
        X_syn, y_syn = X_mem.copy(), y_mem.copy()
    else:
        synth = pd.read_csv(synth_path)
        lab_syn = _resolve_attr(synth, sensitive_attr)
        if lab_syn is None: return None
        y_syn, _ = lab_syn
        # keep only common cols in synth
        if not all(c in synth.columns for c in common_cols): return None
        X_syn = synth[common_cols].astype(np.float32).to_numpy()
        if X_syn.shape[0] < 2 or len(np.unique(y_syn)) < 2:
            return None
    return X_mem, y_mem, X_non, y_non, X_syn, y_syn


def run_cell(ds, gen, eps, seed, sensitive_attr, root, shuffle=False):
    prep = _prepare(ds, gen, eps, seed, sensitive_attr, root)
    if prep is None: return None
    X_mem, y_mem, X_non, y_non, X_syn, y_syn = prep
    if shuffle:
        rng = np.random.default_rng(seed * 100003 + hash(ds) % 997)
        y_syn = rng.permutation(y_syn)
    try:
        r = aia_annamalai(X_mem, y_mem, X_non, y_non, X_syn, y_syn,
                           k=K_MARGINAL, n_queries=N_QUERIES, subsample_n=N_SIDE,
                           encode_n_bins=ENCODE_BINS, rng_seed=seed)
    except Exception as e:
        return {"skipped": f"exc:{type(e).__name__}:{str(e)[:120]}"}
    return {"attacker": "annamalai_recon",
             "bal_mem": r["bal_mem"], "bal_non": r["bal_non"],
             "aia_advantage": r["aia_advantage"],
             "feasible_mem": r["feasible_mem"], "feasible_non": r["feasible_non"],
             "n_queries_pos_only": r["n_queries_pos_only"],
             "backend": r["backend"]}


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
    print("Phase 11 Track B-2 (Annamalai Adv_recon LP, member-vs-nonmember AIA)")
    print("=" * 78)
    print(f"backend       : {'gurobi' if _HAS_GUROBI else 'scipy_highs'}")
    print(f"per-side n    : {N_SIDE}")
    print(f"k-marginal    : {K_MARGINAL}")
    print(f"encode_bins   : {ENCODE_BINS}")
    print(f"NOISE_P99     : +{NOISE_P99}")
    print(f"CALIB_THR     : +{CALIB_THR}")
    print()

    # -------- STEP 1: identity calibration with THIS attacker --------
    print("=" * 78)
    print("STEP 1 - identity calibration (this attacker) over 15 focus pairs")
    print("=" * 78)
    id_rows = []
    t0 = time.time()
    for i, (ds, sa) in enumerate(FOCUS_PAIRS):
        for seed in SEEDS:
            r = run_cell(ds, "identity", 1.0, seed, sa, LADDER)
            if r is None or "skipped" in r: continue
            r.update({"dataset": ds, "sensitive_attr": sa, "seed": seed,
                       "generator": "identity", "epsilon": 1.0})
            id_rows.append(r)
        print(f"  [{i+1:2d}/15]  {ds:22s} {sa:16s}  elapsed {time.time()-t0:.0f}s", flush=True)
    id_df = pd.DataFrame(id_rows)
    id_df.to_csv(OUT / "11TB2_identity_calibration.csv", index=False)

    print(f"\n{'dataset':22s} {'attr':16s} {'n_seeds':>7s} {'bal_mem':>8s} "
           f"{'bal_non':>8s} {'AIA_med':>9s} {'PASS?':>6s}")
    pass_pairs = []
    for (ds, sa), sub in id_df.groupby(["dataset","sensitive_attr"]):
        bm  = float(sub["bal_mem"].median())
        bn  = float(sub["bal_non"].median())
        adv = float(sub["aia_advantage"].median())
        ok  = adv > CALIB_THR
        if ok: pass_pairs.append((ds, sa))
        marker = "PASS" if ok else "FAIL"
        print(f"{ds:22s} {sa:16s} {len(sub):>7d} {bm:>+8.3f} {bn:>+8.3f} "
               f"{adv:>+9.3f} {marker:>6s}")
    print(f"\n  {len(pass_pairs)}/{len(FOCUS_PAIRS)} attributes pass identity calibration")
    if len(pass_pairs) == 0:
        print("ABORT: no attributes pass calibration; nothing to run on DP grid.")
        return 1

    # -------- STEP 2: DP grid + shuffle control --------
    print("\n" + "=" * 78)
    print("STEP 2 - DP grid + shuffle control on calibration-passing attrs")
    print("=" * 78)
    dp_rows = []
    total = len(pass_pairs) * len(DP_GENERATORS) * len(EPSILONS) * len(SEEDS) * 2
    i = 0; t0 = time.time()
    for ds, sa in pass_pairs:
        for gen in DP_GENERATORS:
            for eps in EPSILONS:
                for seed in SEEDS:
                    for shuf in (False, True):
                        i += 1
                        r = run_cell(ds, gen, eps, seed, sa, DP_GRID, shuffle=shuf)
                        if r is None or "skipped" in r: continue
                        r.update({"dataset": ds, "sensitive_attr": sa, "seed": seed,
                                   "generator": gen, "epsilon": eps,
                                   "shuffle": bool(shuf)})
                        dp_rows.append(r)
                    if i % 40 == 0:
                        dt = time.time() - t0
                        eta = dt / i * (total - i)
                        print(f"    {i}/{total} ({100*i/max(total,1):.0f}%)  eta={eta/60:.1f}m", flush=True)
    dp_df = pd.DataFrame(dp_rows)
    dp_df.to_csv(OUT / "11TB2_dp_grid_aia.csv", index=False)
    print(f"\nWrote {OUT/'11TB2_dp_grid_aia.csv'} ({len(dp_df)} rows; {time.time()-t0:.0f}s total)")

    # -------- STEP 3: per (dataset, gen, attr) medians + CIs (real vs shuffle) --------
    print("\n" + "=" * 78)
    print("STEP 3 - per (dataset, gen, attr) medians + 95% CI  "
           "[! = CI excl 0, * = median > NOISE_P99]")
    print("=" * 78)
    trip_rows = []
    for (ds, gen, sa), sub in dp_df[dp_df["shuffle"] == False].groupby(
            ["dataset","generator","sensitive_attr"]):
        vals = sub["aia_advantage"].to_numpy()
        m, lo, hi = boot_median_ci(vals)
        shf = dp_df[(dp_df["dataset"] == ds) & (dp_df["generator"] == gen) &
                    (dp_df["sensitive_attr"] == sa) & (dp_df["shuffle"] == True)]
        shf_med = float(shf["aia_advantage"].median()) if len(shf) else float("nan")
        excess = m - shf_med if not np.isnan(shf_med) else float("nan")
        trip_rows.append({"dataset": ds, "generator": gen, "sensitive_attr": sa,
                           "n_cells": len(sub), "median": m, "ci_lo": lo, "ci_hi": hi,
                           "shuffle_median": shf_med, "excess_over_shuffle": excess,
                           "ci_excludes_zero": (lo > 0.0) or (hi < 0.0),
                           "median_gt_noise_p99": m > NOISE_P99})
    trip_df = pd.DataFrame(trip_rows)
    trip_df.to_csv(OUT / "11TB2_dp_grid_ci.csv", index=False)

    n_excl = int(trip_df["ci_excludes_zero"].sum())
    n_p99  = int(trip_df["median_gt_noise_p99"].sum())
    print(f"  n_triples = {len(trip_df)}  n_ci_excl_0 = {n_excl}  n_median>P99 = {n_p99}")
    print(f"  {'dataset':22s} {'gen':14s} {'attr':16s} {'n':>4s} {'median':>10s} "
           f"{'CI_lo':>10s} {'CI_hi':>10s} {'shuf':>10s} {'excess':>10s} flag")
    for _, r in trip_df.sort_values("median", ascending=False).head(15).iterrows():
        flag = ("!" if r["ci_excludes_zero"] else " ") + ("*" if r["median_gt_noise_p99"] else " ")
        print(f"  {r['dataset']:22s} {r['generator']:14s} {r['sensitive_attr']:16s} "
               f"{int(r['n_cells']):>4d} {r['median']:>+10.4f} {r['ci_lo']:>+10.4f} "
               f"{r['ci_hi']:>+10.4f} {r['shuffle_median']:>+10.4f} "
               f"{r['excess_over_shuffle']:>+10.4f} {flag:>6s}")

    # -------- STEP 4: eps-slope per triple --------
    print("\n" + "=" * 78)
    print("STEP 4 - eps-slope per triple + bootstrap CI over triples")
    print("=" * 78)
    slope_rows = []
    for (ds, gen, sa), sub in dp_df[dp_df["shuffle"] == False].groupby(
            ["dataset","generator","sensitive_attr"]):
        sub = sub.dropna(subset=["aia_advantage","epsilon"])
        if len(sub) < 3: continue
        x = np.log(sub["epsilon"].to_numpy()); y = sub["aia_advantage"].to_numpy()
        if x.std() < 1e-9: continue
        A = np.column_stack([x, np.ones_like(x)])
        b, *_ = np.linalg.lstsq(A, y, rcond=None)
        slope_rows.append({"dataset": ds, "generator": gen, "sensitive_attr": sa,
                            "slope": float(b[0]), "n": len(sub)})
    slp_df = pd.DataFrame(slope_rows)
    slp_df.to_csv(OUT / "11TB2_eps_slope.csv", index=False)
    s = slp_df["slope"].to_numpy()
    if len(s):
        m_med, lo_med, hi_med = boot_median_ci(s)
        n_p99 = int((np.abs(s) > NOISE_P99).sum())
        print(f"  n_triples={len(s)}  median slope={m_med:+.5f}  CI=[{lo_med:+.5f}, "
               f"{hi_med:+.5f}]  incl_zero={not ((lo_med>0) or (hi_med<0))}  "
               f"|slope|>P99: {n_p99}/{len(s)}")

    # -------- STEP 5: verdict --------
    print("\n" + "=" * 78)
    print("STEP 5 - PER-ATTACKER VERDICT")
    print("=" * 78)
    dp_pool, dp_lo, dp_hi = boot_median_ci(dp_df[dp_df["shuffle"]==False]["aia_advantage"].to_numpy())
    sh_pool, sh_lo, sh_hi = boot_median_ci(dp_df[dp_df["shuffle"]==True ]["aia_advantage"].to_numpy())
    max_trip = float(trip_df["median"].max())
    max_excess = float(trip_df["excess_over_shuffle"].max())
    print(f"  id_pass          : {len(pass_pairs)}/{len(FOCUS_PAIRS)}")
    print(f"  DP pool median   : {dp_pool:+.4f}  CI=[{dp_lo:+.4f}, {dp_hi:+.4f}]")
    print(f"  shuffle pool med : {sh_pool:+.4f}  CI=[{sh_lo:+.4f}, {sh_hi:+.4f}]")
    print(f"  max triple med   : {max_trip:+.4f}")
    print(f"  max triple excess over shuffle: {max_excess:+.4f}")
    print(f"  n_ci_excl_0      : {n_excl}/{len(trip_df)}")
    print(f"  n_median>P99     : {n_p99}/{len(trip_df)}")
    null_holds = (max_trip <= NOISE_P99) and (n_excl <= max(2, int(0.1 * len(trip_df))))
    print(f"\n  NULL_HOLDS (advantage bounded by noise floor): {'YES' if null_holds else 'NO'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
