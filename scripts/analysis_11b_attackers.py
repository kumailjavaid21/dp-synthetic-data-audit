"""Phase 11B - Attacker-robustness check for the corrected AIA.

Re-run the member-vs-nonmember AIA with knn3 and knn5 (distance-weighted)
in addition to the 1-NN baseline. Show the DP null survives under each
attacker that PASSES its own identity-release positive control.

Reuses the 10E harness verbatim (numpy brute-force k-NN, same feature
space, same X_syn:=X_mem override for identity).

MANDATORY: any attacker whose identity-release pooled median AIA is
< 0.30 fails the positive control and is EXCLUDED from the robustness
claim - do not report its null as evidence.

No non-ASCII in prints. cd /d/myproject && PYTHONHASHSEED=0.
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
EPSILONS   = [0.5, 1.0, 2.0, 3.0, 5.0]
DP_GENERATORS = ["dp_aim", "mst", "dp_ctgan", "dp_diffusion", "dp_privbayes", "pate_gan"]
NOISE_P99  = 0.0323
N_BOOT     = 10000
CI_SEED    = 20260810


def _weighted_knn_vote(labels_k, weights_k, n_classes):
    """Vectorised weighted vote across k nearest neighbours.
    labels_k: (n_batch, k) int; weights_k: (n_batch, k) float.
    """
    n_batch, k = labels_k.shape
    onehot = np.zeros((n_batch, k, n_classes), dtype=np.float32)
    onehot[np.arange(n_batch)[:, None], np.arange(k)[None, :], labels_k] = 1.0
    weighted = onehot * weights_k[:, :, None]
    scores = weighted.sum(axis=1)
    return np.argmax(scores, axis=1).astype(labels_k.dtype)


def _brute_knn_predict(X_syn, y_syn, X_query, k=1, batch=500):
    """k-NN with inverse-distance weighting for k>1, plain 1-NN for k=1.
    Uses numpy brute force with squared-distance argpartition."""
    n_q = X_query.shape[0]
    preds = np.empty(n_q, dtype=y_syn.dtype)
    syn_sq = (X_syn * X_syn).sum(axis=1)
    n_classes = int(y_syn.max()) + 1 if len(y_syn) else 1
    for i in range(0, n_q, batch):
        j = min(i + batch, n_q)
        q = X_query[i:j]
        q_sq = (q * q).sum(axis=1, keepdims=True)
        dist = q_sq + syn_sq[None, :] - 2 * (q @ X_syn.T)
        dist = np.maximum(dist, 0)
        if k == 1:
            preds[i:j] = y_syn[np.argmin(dist, axis=1)]
        else:
            k_eff = min(k, dist.shape[1])
            top_k_idx = np.argpartition(dist, kth=k_eff - 1, axis=1)[:, :k_eff]
            top_k_labels = y_syn[top_k_idx]
            top_k_dist = np.take_along_axis(dist, top_k_idx, axis=1)
            weights = 1.0 / (np.sqrt(top_k_dist) + 1e-9)
            preds[i:j] = _weighted_knn_vote(top_k_labels, weights, n_classes)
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


def aia_one_cell_knn(ds, gen, eps, seed, sensitive_attr, k, root):
    """Same as 10E aia_one_cell but parameterised by k."""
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
    if X_syn.shape[0] < 2 or len(np.unique(y_syn)) < 2: return None
    pred_mem = _brute_knn_predict(X_syn, y_syn, X_mem, k=k)
    pred_non = _brute_knn_predict(X_syn, y_syn, X_non, k=k)
    try:
        bal_mem = float(balanced_accuracy_score(y_mem, pred_mem))
        bal_non = float(balanced_accuracy_score(y_non, pred_non))
    except Exception:
        return None
    return {"bal_mem": bal_mem, "bal_non": bal_non, "aia_advantage": bal_mem - bal_non,
             "k": k}


def boot_median_ci(arr, n_boot=N_BOOT, seed=CI_SEED):
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0: return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.median(a[idx], axis=1)
    return float(np.median(a)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    print("=" * 78)
    print("Phase 11B - Attacker-robustness check")
    print("=" * 78)
    print(f"NOISE_P99 = +{NOISE_P99:.4f}")
    print(f"Attackers: knn1 (baseline, matches 10E), knn3, knn5 (both distance-weighted)")
    print()

    attackers = [("knn1", 1), ("knn3", 3), ("knn5", 5)]

    # 1. Identity positive-control gate for each attacker
    print("=" * 78)
    print("STEP 1 - Identity positive-control gate (each attacker)")
    print("=" * 78)
    id_rows = []
    for name, k in attackers:
        print(f"\n  attacker: {name}  (k={k})", flush=True)
        for ds, sa in FOCUS_PAIRS:
            for seed in SEEDS:
                r = aia_one_cell_knn(ds, "identity", 1.0, seed, sa, k, LADDER)
                if r is None: continue
                r.update({"attacker": name, "dataset": ds, "generator": "identity",
                          "epsilon": 1.0, "seed": seed, "sensitive_attr": sa})
                id_rows.append(r)
    id_df = pd.DataFrame(id_rows)

    gate_pass = {}
    for name, k in attackers:
        vals = id_df[id_df["attacker"] == name]["aia_advantage"].to_numpy()
        m, lo, hi = boot_median_ci(vals)
        passing = m > 0.30
        gate_pass[name] = passing
        print(f"  {name:6s}: n={len(vals)}  pooled identity AIA median = {m:+.4f}  "
               f"CI=[{lo:+.4f}, {hi:+.4f}]  gate {'PASS' if passing else 'FAIL'}")

    active = [(n, k) for n, k in attackers if gate_pass[n]]
    if not active:
        print("\nNo attacker passed the positive control - stopping.")
        return 1
    print(f"\nActive attackers (passing gate): {[n for n, _ in active]}")

    # 2. DP grid + ladder for active attackers
    print("\n" + "=" * 78)
    print("STEP 2 - DP grid + ladder for active attackers")
    print("=" * 78)
    rows = list(id_df.to_dict("records"))
    # Ladder: nonprivate_ctgan + nonprivate_marginal
    for name, k in active:
        print(f"\n  attacker {name}: ladder (nonprivate_ctgan + nonprivate_marginal)", flush=True)
        for ds, sa in FOCUS_PAIRS:
            for gen in ("nonprivate_ctgan", "nonprivate_marginal"):
                for seed in SEEDS:
                    r = aia_one_cell_knn(ds, gen, 1.0, seed, sa, k, LADDER)
                    if r is None: continue
                    r.update({"attacker": name, "dataset": ds, "generator": gen,
                              "epsilon": 1.0, "seed": seed, "sensitive_attr": sa})
                    rows.append(r)
    # DP grid
    total = len(active) * len(FOCUS_PAIRS) * len(DP_GENERATORS) * len(EPSILONS) * len(SEEDS)
    i = 0
    t0 = time.time()
    for name, k in active:
        print(f"\n  attacker {name}: DP grid", flush=True)
        for ds, sa in FOCUS_PAIRS:
            for gen in DP_GENERATORS:
                for eps in EPSILONS:
                    for seed in SEEDS:
                        i += 1
                        r = aia_one_cell_knn(ds, gen, eps, seed, sa, k, DP_GRID)
                        if r is None: continue
                        r.update({"attacker": name, "dataset": ds, "generator": gen,
                                  "epsilon": eps, "seed": seed, "sensitive_attr": sa})
                        rows.append(r)
                        if i % 60 == 0:
                            dt = time.time() - t0
                            eta = dt / i * (total - i)
                            print(f"    progress {i}/{total} ({100*i/total:.0f}%)  eta={eta/60:.1f}m", flush=True)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / "11B_attacker_robustness.csv", index=False)
    print(f"\nWrote {OUT / '11B_attacker_robustness.csv'} ({len(out_df)} rows)")

    # 3. Per-attacker summary + verdict
    print("\n" + "=" * 78)
    print("STEP 3 - Per-attacker summary")
    print("=" * 78)
    verdict_rows = []
    for name, k in attackers:
        print(f"\n[{name}]  (k={k})")
        sub_id = out_df[(out_df["attacker"]==name) & (out_df["generator"]=="identity")]
        m_id, lo_id, hi_id = boot_median_ci(sub_id["aia_advantage"].to_numpy())
        print(f"  identity pooled median = {m_id:+.4f}  CI=[{lo_id:+.4f}, {hi_id:+.4f}]  "
               f"gate = {'PASS' if gate_pass[name] else 'FAIL'}")
        if not gate_pass[name]:
            print(f"  (skipped - failed gate; DP results not diagnostic for this attacker)")
            verdict_rows.append({"attacker": name, "gate_pass": False,
                                  "identity_pooled_median": m_id,
                                  "dp_pooled_median": float("nan"),
                                  "max_gen_attr_median": float("nan"),
                                  "n_ci_exclude_zero": 0, "n_gen_attr": 0,
                                  "null_holds": False})
            continue
        # DP grid median
        dp_sub = out_df[(out_df["attacker"]==name) & out_df["generator"].isin(DP_GENERATORS)]
        m_dp, lo_dp, hi_dp = boot_median_ci(dp_sub["aia_advantage"].to_numpy())
        print(f"  DP-grid pooled median  = {m_dp:+.4f}  CI=[{lo_dp:+.4f}, {hi_dp:+.4f}]")
        # Per (gen, attr) medians + CIs
        print(f"  Per (generator, attribute) medians (* = median > NOISE_P99):")
        print(f"    {'generator':14s} {'attr':16s} {'n':>4s} {'median':>10s} {'CI_lo':>10s} {'CI_hi':>10s} {'excl0':>6s}")
        n_excl = 0
        max_m = -np.inf
        max_key = None
        for (gen, attr), s in dp_sub.groupby(["generator","sensitive_attr"]):
            vals = s["aia_advantage"].to_numpy()
            m, lo, hi = boot_median_ci(vals)
            excl = (lo > 0.0) or (hi < 0.0)
            n_excl += int(excl)
            marker = "*" if m > NOISE_P99 else ""
            print(f"    {gen:14s} {attr:16s} {len(vals):>4d} "
                   f"{m:>+10.4f}{marker:<1s} {lo:>+10.4f} {hi:>+10.4f} "
                   f"{'YES' if excl else 'no':>6s}")
            if m > max_m:
                max_m = m; max_key = (gen, attr)
        print(f"  Summary: max (gen, attr) median = {max_m:+.4f} at {max_key};  "
               f"{n_excl}/36 CIs exclude zero")
        null_holds = (max_m <= NOISE_P99) and (n_excl <= 2)
        print(f"  VERDICT for {name}: null {'HOLDS' if null_holds else 'CHALLENGED'}")
        verdict_rows.append({"attacker": name, "gate_pass": True,
                              "identity_pooled_median": m_id,
                              "dp_pooled_median": m_dp,
                              "max_gen_attr_median": max_m,
                              "n_ci_exclude_zero": n_excl, "n_gen_attr": 36,
                              "null_holds": null_holds})
    verdict_df = pd.DataFrame(verdict_rows)
    verdict_df.to_csv(OUT / "11B_attacker_verdict.csv", index=False)

    # 4. Final verdict table
    print("\n" + "=" * 78)
    print("FINAL: attacker | id_gate | dp_med | max_(gen,attr)_med | n_excl_0 | null_holds")
    print("=" * 78)
    for _, r in verdict_df.iterrows():
        gate = "PASS" if r['gate_pass'] else "FAIL"
        nh = "YES" if r['null_holds'] else "no"
        print(f"  {r['attacker']:6s}  {gate}  {r['identity_pooled_median']:+.4f}  "
               f"{r['dp_pooled_median']:+.4f}  {r['max_gen_attr_median']:+.4f}  "
               f"{int(r['n_ci_exclude_zero'])}/{int(r['n_gen_attr'])}  {nh}")
    print()
    passing = verdict_df[verdict_df["gate_pass"]]
    all_hold = bool((passing["null_holds"]).all()) if len(passing) else False
    print(f"Across {len(passing)}/{len(verdict_df)} attackers passing the gate, "
           f"null holds on {'all' if all_hold else 'some'} of them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
