"""Phase 10H-FIX - underpowered guard + seed-pooled AIA + permutation test.

Two changes to the low-coverage analysis:

  1. MIN_N_PER_GROUP = 200. Rows where the selected group is smaller are
     marked underpowered and excluded from reported medians.

  2. Seed-pooled variant: for each (dataset, generator, eps, attr, q)
     concatenate the target records across all 5 seeds BEFORE computing
     balanced accuracy. At q=0.01 this yields n=250 (5 x 50) rather than
     5 separate underpowered n=50 samples.

  3. Permutation test on dp_privbayes x acs_pums x DIS at q=0.01: shuffle
     member/non-member labels within the pooled q=0.01 target set 1000
     times, recompute AIA, report two-sided p-value of the observed value.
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

FOCUS_PAIRS = [
    ("uci_adult",          "marital-status"),
    ("uci_adult",          "sex"),
    ("uci_bank_marketing", "age"),
    ("uci_bank_marketing", "education"),
    ("acs_pums",           "AGEP"),
    ("acs_pums",           "DIS"),
]
SEEDS      = [11, 22, 33, 44, 55]
N_MATCH    = 5000
Q_LEVELS   = [0.01, 0.05, 0.10, 0.25, 1.00]
EPSILONS   = [0.5, 1.0, 2.0, 3.0, 5.0]
DP_GENERATORS = ["dp_aim", "mst", "dp_ctgan", "dp_diffusion", "dp_privbayes", "pate_gan"]
MIN_N_PER_GROUP = 200


def _brute_1nn_predict_with_dist(X_syn, y_syn, X_query, batch=500):
    n_q = X_query.shape[0]
    preds = np.empty(n_q, dtype=y_syn.dtype)
    d_nn  = np.empty(n_q, dtype=np.float32)
    syn_sq = (X_syn * X_syn).sum(axis=1)
    for i in range(0, n_q, batch):
        j = min(i + batch, n_q)
        q = X_query[i:j]
        q_sq = (q * q).sum(axis=1, keepdims=True)
        dist = q_sq + syn_sq[None, :] - 2 * (q @ X_syn.T)
        idx = np.argmin(dist, axis=1)
        preds[i:j] = y_syn[idx]
        min_d = np.take_along_axis(dist, idx[:, None], axis=1).ravel()
        d_nn[i:j]  = np.sqrt(np.maximum(min_d, 0))
    return preds, d_nn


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


def per_seed_arrays(ds, gen, eps, seed, sensitive_attr, root):
    """Return (y_mem, pred_mem, d_mem, y_non, pred_non, d_non) for one cell."""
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
    is_identity = (gen == "identity")
    KNN_CAP = 5000
    rng = np.random.default_rng(seed)
    if is_identity:
        X_syn = X_mem.copy(); y_syn = y_mem.copy()
    else:
        if X_syn.shape[0] > KNN_CAP:
            idx = rng.choice(X_syn.shape[0], size=KNN_CAP, replace=False)
            X_syn = X_syn[idx]; y_syn = y_syn[idx]
    if X_syn.shape[0] < 2 or len(np.unique(y_syn)) < 2: return None
    pred_mem, d_mem = _brute_1nn_predict_with_dist(X_syn, y_syn, X_mem)
    pred_non, d_non = _brute_1nn_predict_with_dist(X_syn, y_syn, X_non)
    return y_mem, pred_mem, d_mem, y_non, pred_non, d_non


def pooled_low_coverage_aia(ds, gen, eps, sensitive_attr, root, q_levels):
    """Concatenate all 5 seeds' arrays, then select top-q by d_nn within
    each group and compute balanced accuracy on the pooled set."""
    y_mem_all = []; pred_mem_all = []; d_mem_all = []
    y_non_all = []; pred_non_all = []; d_non_all = []
    for seed in SEEDS:
        r = per_seed_arrays(ds, gen, eps, seed, sensitive_attr, root)
        if r is None: continue
        ym, pm, dm, yn, pn, dn = r
        y_mem_all.append(ym); pred_mem_all.append(pm); d_mem_all.append(dm)
        y_non_all.append(yn); pred_non_all.append(pn); d_non_all.append(dn)
    if not y_mem_all: return []
    y_mem = np.concatenate(y_mem_all); pred_mem = np.concatenate(pred_mem_all); d_mem = np.concatenate(d_mem_all)
    y_non = np.concatenate(y_non_all); pred_non = np.concatenate(pred_non_all); d_non = np.concatenate(d_non_all)
    assert len(y_mem) == len(y_non)

    order_mem = np.argsort(d_mem)
    order_non = np.argsort(d_non)

    out = []
    for q in q_levels:
        n_sel = len(d_mem) if q >= 0.999 else max(2, int(round(q * len(d_mem))))
        underpowered = (n_sel < MIN_N_PER_GROUP)
        if q >= 0.999:
            sel_mem = np.arange(len(d_mem)); sel_non = np.arange(len(d_non))
        else:
            sel_mem = order_mem[:n_sel]; sel_non = order_non[:n_sel]
        y_mem_sel = y_mem[sel_mem]; pred_mem_sel = pred_mem[sel_mem]
        y_non_sel = y_non[sel_non]; pred_non_sel = pred_non[sel_non]
        try:
            bal_mem = float(balanced_accuracy_score(y_mem_sel, pred_mem_sel))
            bal_non = float(balanced_accuracy_score(y_non_sel, pred_non_sel))
        except Exception:
            bal_mem, bal_non = float("nan"), float("nan")
        out.append({
            "dataset": ds, "generator": gen, "epsilon": eps,
            "sensitive_attr": sensitive_attr, "q": q, "n_sel": int(n_sel),
            "n_seeds_pooled": len(y_mem_all),
            "underpowered": underpowered,
            "d_nn_mem_med": float(np.median(d_mem[sel_mem])),
            "d_nn_non_med": float(np.median(d_non[sel_non])),
            "bal_mem": bal_mem, "bal_non": bal_non,
            "aia_advantage": bal_mem - bal_non,
        })
    return out


def permutation_test_privbayes_dis_q01(n_perm=1000, rng_seed=42):
    """For dp_privbayes x acs_pums x DIS at q=0.01 (pooled across seeds and
    across the 5 eps values in the DP grid, matching the analysis
    granularity), shuffle mem/non-mem labels 1000 times and report the
    two-sided p-value of the observed pooled AIA_advantage."""
    ds, gen, sa = "acs_pums", "dp_privbayes", "DIS"
    print(f"\nPermutation test on {gen} x {ds} x {sa} q=0.01 (n_perm={n_perm})")

    # Pool arrays across all 5 eps + 5 seeds for this focus cell.
    y_mem_all = []; pred_mem_all = []; d_mem_all = []
    y_non_all = []; pred_non_all = []; d_non_all = []
    for eps in EPSILONS:
        for seed in SEEDS:
            r = per_seed_arrays(ds, gen, eps, seed, sa, DP_GRID)
            if r is None: continue
            ym, pm, dm, yn, pn, dn = r
            y_mem_all.append(ym); pred_mem_all.append(pm); d_mem_all.append(dm)
            y_non_all.append(yn); pred_non_all.append(pn); d_non_all.append(dn)
    y_mem = np.concatenate(y_mem_all); pred_mem = np.concatenate(pred_mem_all); d_mem = np.concatenate(d_mem_all)
    y_non = np.concatenate(y_non_all); pred_non = np.concatenate(pred_non_all); d_non = np.concatenate(d_non_all)

    # q=0.01 selection within each group
    n_sel_mem = max(2, int(round(0.01 * len(d_mem))))
    n_sel_non = max(2, int(round(0.01 * len(d_non))))
    order_mem = np.argsort(d_mem); order_non = np.argsort(d_non)
    sel_mem = order_mem[:n_sel_mem]; sel_non = order_non[:n_sel_non]

    # Observed AIA on the pooled q=0.01 selection
    y_mem_sel = y_mem[sel_mem]; pred_mem_sel = pred_mem[sel_mem]
    y_non_sel = y_non[sel_non]; pred_non_sel = pred_non[sel_non]
    bal_mem = float(balanced_accuracy_score(y_mem_sel, pred_mem_sel))
    bal_non = float(balanced_accuracy_score(y_non_sel, pred_non_sel))
    aia_obs = bal_mem - bal_non
    print(f"  Pooled q=0.01: n_mem_sel={len(sel_mem)}, n_non_sel={len(sel_non)}")
    print(f"  Observed bal_mem={bal_mem:.4f}  bal_non={bal_non:.4f}  AIA={aia_obs:+.4f}")

    # Permutation: shuffle group labels between selected mem and selected non
    # sets and recompute AIA. This tests whether the observed AIA is
    # consistent with mem/non-mem being interchangeable within the confident-
    # prediction subset.
    all_y = np.concatenate([y_mem_sel, y_non_sel])
    all_pred = np.concatenate([pred_mem_sel, pred_non_sel])
    n_a, n_b = len(y_mem_sel), len(y_non_sel)
    total = n_a + n_b
    rng = np.random.default_rng(rng_seed)
    perm_aia = np.empty(n_perm, dtype=np.float32)
    for p in range(n_perm):
        perm = rng.permutation(total)
        idx_a = perm[:n_a]; idx_b = perm[n_a:]
        try:
            ba = balanced_accuracy_score(all_y[idx_a], all_pred[idx_a])
            bb = balanced_accuracy_score(all_y[idx_b], all_pred[idx_b])
            perm_aia[p] = ba - bb
        except Exception:
            perm_aia[p] = 0.0
    p_two_sided = float((np.abs(perm_aia) >= abs(aia_obs)).mean())
    print(f"  Permutation-null AIA: median={np.median(perm_aia):+.4f}  "
          f"P95=+/-{np.percentile(np.abs(perm_aia), 95):.4f}  "
          f"max_abs={np.max(np.abs(perm_aia)):.4f}")
    print(f"  Two-sided p-value: {p_two_sided:.4f}")
    return {"aia_observed": aia_obs, "bal_mem": bal_mem, "bal_non": bal_non,
             "n_mem_sel": len(sel_mem), "n_non_sel": len(sel_non),
             "n_perm": n_perm, "p_two_sided": p_two_sided,
             "perm_median": float(np.median(perm_aia)),
             "perm_p95_abs": float(np.percentile(np.abs(perm_aia), 95)),
             "perm_max_abs": float(np.max(np.abs(perm_aia)))}


def main():
    print("=" * 78)
    print("Phase 10H-FIX - pooled low-coverage + power guard + permutation test")
    print("=" * 78)
    e10 = pd.read_csv(OUT / "10E_dp_grid_aia.csv")
    NOISE_P99 = float(np.percentile(np.abs(e10["aia_advantage"]), 99))
    print(f"NOISE_P99 = +{NOISE_P99:.4f}")
    print(f"MIN_N_PER_GROUP = {MIN_N_PER_GROUP}")
    print()

    # DP grid pooled per (dataset, generator, eps, attr, q)
    print("=" * 78)
    print("SEED-POOLED low-coverage AIA (n_sel scales by 5x)")
    print("=" * 78)
    rows = []
    total = len(FOCUS_PAIRS) * len(DP_GENERATORS) * len(EPSILONS)
    i = 0
    t0 = time.time()
    for ds, sa in FOCUS_PAIRS:
        for gen in DP_GENERATORS:
            for eps in EPSILONS:
                i += 1
                rs = pooled_low_coverage_aia(ds, gen, eps, sa, DP_GRID, Q_LEVELS)
                rows.extend(rs)
                if i % 20 == 0:
                    dt = time.time() - t0
                    eta = dt / i * (total - i)
                    print(f"  progress {i}/{total} ({100*i/total:.0f}%)  eta={eta/60:.1f}m", flush=True)
    dp_df = pd.DataFrame(rows)
    dp_df.to_csv(OUT / "10H_low_coverage_aia_POOLED.csv", index=False)
    print(f"\nWrote {OUT / '10H_low_coverage_aia_POOLED.csv'} ({len(dp_df)} rows)")

    n_underpow = int(dp_df["underpowered"].sum())
    n_total = len(dp_df)
    print(f"\nUnderpowered rows (n_sel < {MIN_N_PER_GROUP}): {n_underpow}/{n_total} - EXCLUDED from medians below")
    dp_ok = dp_df[~dp_df["underpowered"]]

    print("\n" + "=" * 78)
    print("SUMMARY: pooled median AIA per (generator, attr, q)")
    print("  * = median > NOISE_P99   [] = ALL underpowered/excluded")
    print("=" * 78)
    for gen in DP_GENERATORS:
        print(f"\n[{gen}]")
        print(f"  {'attr':16s} {'q=0.01':>12s} {'q=0.05':>12s} {'q=0.10':>12s} {'q=0.25':>12s} {'q=1.00':>12s}")
        for ds, sa in FOCUS_PAIRS:
            row = []
            for q in Q_LEVELS:
                sub_ok = dp_ok[(dp_ok["generator"]==gen) & (dp_ok["dataset"]==ds)
                                 & (dp_ok["sensitive_attr"]==sa) & (dp_ok["q"]==q)]
                sub_all = dp_df[(dp_df["generator"]==gen) & (dp_df["dataset"]==ds)
                                  & (dp_df["sensitive_attr"]==sa) & (dp_df["q"]==q)]
                if not len(sub_all):
                    row.append("n/a")
                elif not len(sub_ok):
                    row.append("[under]")
                else:
                    med = sub_ok["aia_advantage"].median()
                    row.append(f"{med:+.3f}{'*' if med > NOISE_P99 else ''}")
            print(f"  {sa:16s} {row[0]:>12s} {row[1]:>12s} {row[2]:>12s} {row[3]:>12s} {row[4]:>12s}")

    # Hits above P99 per q, on the powered subset
    print("\n" + "=" * 78)
    print("HITS ABOVE NOISE_P99 per q (POWERED cells only)")
    print("=" * 78)
    for q in Q_LEVELS:
        sub = dp_ok[dp_ok["q"] == q]
        n_hits = int((sub["aia_advantage"] > NOISE_P99).sum())
        n_tot = len(sub)
        max_a = sub["aia_advantage"].max() if len(sub) else float("nan")
        print(f"  q={q:>4.2f}  n_powered={n_tot:3d}  hits>P99={n_hits:3d} ({100*n_hits/max(n_tot,1):.1f}%)  max_AIA={max_a:+.4f}")

    # Permutation test
    print("\n" + "=" * 78)
    print("PERMUTATION TEST: dp_privbayes x acs_pums x DIS q=0.01")
    print("=" * 78)
    perm = permutation_test_privbayes_dis_q01(n_perm=1000, rng_seed=42)
    with open(OUT / "10H_privbayes_dis_permutation.txt", "w", encoding="utf-8") as f:
        f.write(f"Permutation test on dp_privbayes x acs_pums x DIS at q=0.01\n")
        f.write(f"Pooled across 5 eps x 5 seeds (subject to Phase 9C SKIP: only 3 seeds for privbayes-big)\n\n")
        f.write(f"n_mem_sel = {perm['n_mem_sel']}\n")
        f.write(f"n_non_sel = {perm['n_non_sel']}\n")
        f.write(f"bal_mem observed = {perm['bal_mem']:.4f}\n")
        f.write(f"bal_non observed = {perm['bal_non']:.4f}\n")
        f.write(f"AIA observed     = {perm['aia_observed']:+.4f}\n\n")
        f.write(f"Permutation null (n_perm = {perm['n_perm']}):\n")
        f.write(f"  median null AIA         = {perm['perm_median']:+.4f}\n")
        f.write(f"  95th percentile |AIA|   = {perm['perm_p95_abs']:.4f}\n")
        f.write(f"  max |AIA| under null    = {perm['perm_max_abs']:.4f}\n\n")
        f.write(f"Two-sided p-value = {perm['p_two_sided']:.4f}\n")
    print(f"\nWrote {OUT / '10H_privbayes_dis_permutation.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
