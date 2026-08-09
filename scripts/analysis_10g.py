"""Phase 10G - Worst-case (outlier) record AIA.

DP is a worst-case guarantee. Do the most vulnerable (outlier) records leak?

For each (dataset, seed):
  1. Compute isolation score for each real train row = distance to 5th nearest
     neighbour within real train (excluding self). Same for real test rows,
     with real_test as own reference.
  2. Select top-q fraction most isolated members.
  3. Select non-members by nearest-isolation-score matching (greedy) so
     the two groups have comparable isolation distributions. Assert size match
     and report the balance diagnostic.
  4. Run 1-NN attacker on synth (same as 10E), evaluate AIA on the matched
     worst-case member vs non-member sets.

q in [0.01, 0.05, 0.10, 0.25, 1.00]. q=1.00 = full set = 10E consistency.

Positive control: identity release must show large worst-case AIA (at least
as large as full-set identity AIA).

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

# Runtime control: if all cells at 5 eps takes too long, drop to 3 eps.
EPSILONS = [0.5, 1.0, 2.0, 3.0, 5.0]
DP_GENERATORS = ["dp_aim", "mst", "dp_ctgan", "dp_diffusion", "dp_privbayes", "pate_gan"]


def _brute_1nn_predict(X_syn: np.ndarray, y_syn: np.ndarray,
                        X_query: np.ndarray, batch: int = 500) -> np.ndarray:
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


def _resolve_attr(df: pd.DataFrame, spec: str):
    if spec in df.columns:
        u = sorted(set(df[spec].astype(str).tolist()))
        y = np.asarray(pd.Categorical(df[spec].astype(str), categories=u).codes)
        return y, [spec]
    ohe = [c for c in df.columns if str(c).startswith(spec + "_")]
    if not ohe: return None
    y = df[ohe].astype(np.float32).to_numpy().argmax(axis=1).astype(np.int64)
    return y, ohe


_split_cache: dict = {}
def load_splits(ds: str, seed: int):
    if ds not in _split_cache:
        d = get_dataset(ds)
        _split_cache[ds] = (d.load_train(), d.load_test())
    tr, te = _split_cache[ds]
    n_target = min(N_MATCH, len(tr), len(te))
    tr_sub = tr.sample(n=n_target, random_state=seed).reset_index(drop=True)
    te_sub = te.sample(n=n_target, random_state=seed).reset_index(drop=True)
    return tr_sub, te_sub


def _isolation_5nn(X: np.ndarray, batch: int = 256) -> np.ndarray:
    """For each row in X, distance to its 5th-nearest other row within X
    (excluding self). Numpy brute force in chunks."""
    n = X.shape[0]
    iso = np.empty(n, dtype=np.float32)
    X_sq = (X * X).sum(axis=1)
    for i in range(0, n, batch):
        j = min(i + batch, n)
        q = X[i:j]
        q_sq = (q * q).sum(axis=1, keepdims=True)
        dist = q_sq + X_sq[None, :] - 2 * (q @ X.T)
        # exclude self (diagonal): set to +inf for the row indices this batch owns
        # dist has shape (j-i, n); the self column for row i+r is index i+r
        for r in range(j - i):
            dist[r, i + r] = np.inf
        # 5th nearest = 5th smallest (indices 0..4 → take index 4)
        # partial-sort each row, take element at index 4
        # note: dist may be tiny negative from floating-point; clip.
        dist = np.maximum(dist, 0)
        sorted5 = np.partition(dist, kth=4, axis=1)[:, :5]
        iso[i:j] = np.sqrt(sorted5[:, 4])
    return iso


def _quantile_match(iso_mem_sel: np.ndarray, iso_non: np.ndarray,
                     top_idx_mem: np.ndarray) -> np.ndarray:
    """Greedy nearest-isolation-score matching. For each member in the top-q
    set, pick the closest-isolation non-member without replacement.
    Return non-member indices (into iso_non)."""
    # Sort non-members by iso_non ascending; take greedy match
    order_non = np.argsort(iso_non)
    iso_non_sorted = iso_non[order_non]
    used = np.zeros(len(iso_non), dtype=bool)
    chosen = np.empty(len(top_idx_mem), dtype=np.int64)
    # For each selected member, binary search into iso_non_sorted for closest unused
    for k, m_idx in enumerate(top_idx_mem):
        target = iso_mem_sel[k]
        # Find insertion position
        pos = int(np.searchsorted(iso_non_sorted, target))
        # Expand outward until we find an unused index
        left, right = pos - 1, pos
        while True:
            if right < len(iso_non_sorted) and not used[order_non[right]]:
                pick = order_non[right]
                used[pick] = True
                chosen[k] = pick
                break
            if left >= 0 and not used[order_non[left]]:
                pick = order_non[left]
                used[pick] = True
                chosen[k] = pick
                break
            # fall through: expand
            if right >= len(iso_non_sorted) and left < 0:
                # No unused left; take any
                remaining = np.where(~used)[0]
                if len(remaining) == 0:
                    raise RuntimeError("ran out of non-members to match")
                pick = order_non[remaining[0]]
                used[pick] = True
                chosen[k] = pick
                break
            left -= 1
            right += 1
    return chosen


def worst_case_aia(ds: str, gen: str, eps: float, seed: int,
                     sensitive_attr: str, q_levels: list[float],
                     root: Path) -> list[dict]:
    synth_path = root / ds / gen / f"eps{eps}" / f"seed{seed}" / "synth.csv"
    if not synth_path.exists(): return []
    synth = pd.read_csv(synth_path)
    tr_sub, te_sub = load_splits(ds, seed)

    lab_mem = _resolve_attr(tr_sub, sensitive_attr)
    lab_non = _resolve_attr(te_sub, sensitive_attr)
    lab_syn = _resolve_attr(synth, sensitive_attr)
    if lab_mem is None or lab_non is None or lab_syn is None: return []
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

    # Isolation scores in the SHARED feature space
    iso_mem = _isolation_5nn(X_mem)
    iso_non = _isolation_5nn(X_non)

    # Cap synth for KNN tractability (same as 10E)
    KNN_CAP = 5000
    rng = np.random.default_rng(seed)
    if X_syn.shape[0] > KNN_CAP:
        idx = rng.choice(X_syn.shape[0], size=KNN_CAP, replace=False)
        X_syn = X_syn[idx]; y_syn = y_syn[idx]
    if X_syn.shape[0] < 2 or len(np.unique(y_syn)) < 2:
        return []

    # Full-set predictions once (reuse for all q levels)
    pred_mem_all = _brute_1nn_predict(X_syn, y_syn, X_mem)
    pred_non_all = _brute_1nn_predict(X_syn, y_syn, X_non)

    out = []
    # Sort members by isolation desc (most isolated first)
    order_mem = np.argsort(-iso_mem)
    for q in q_levels:
        if q >= 0.999:
            sel_mem = np.arange(len(iso_mem))
            sel_non = np.arange(len(iso_non))
        else:
            n_sel = max(2, int(round(q * len(iso_mem))))
            sel_mem = order_mem[:n_sel]
            iso_mem_sel = iso_mem[sel_mem]
            sel_non = _quantile_match(iso_mem_sel, iso_non, sel_mem)
        assert len(sel_mem) == len(sel_non), f"size mismatch {len(sel_mem)} vs {len(sel_non)}"
        # Balance diagnostic
        iso_m_med = float(np.median(iso_mem[sel_mem])); iso_n_med = float(np.median(iso_non[sel_non]))
        iso_m_mean = float(np.mean(iso_mem[sel_mem])); iso_n_mean = float(np.mean(iso_non[sel_non]))
        iso_m_sd = float(np.std(iso_mem[sel_mem])); iso_n_sd = float(np.std(iso_non[sel_non]))
        # AIA
        y_mem_sel = y_mem[sel_mem]; pred_mem_sel = pred_mem_all[sel_mem]
        y_non_sel = y_non[sel_non]; pred_non_sel = pred_non_all[sel_non]
        try:
            bal_mem = float(balanced_accuracy_score(y_mem_sel, pred_mem_sel))
            bal_non = float(balanced_accuracy_score(y_non_sel, pred_non_sel))
        except Exception:
            bal_mem, bal_non = float("nan"), float("nan")
        out.append({
            "dataset": ds, "generator": gen, "epsilon": eps, "seed": seed,
            "sensitive_attr": sensitive_attr, "q": q, "n_sel": int(len(sel_mem)),
            "iso_mem_med": iso_m_med, "iso_non_med": iso_n_med,
            "iso_mem_mean": iso_m_mean, "iso_non_mean": iso_n_mean,
            "iso_mem_sd": iso_m_sd, "iso_non_sd": iso_n_sd,
            "iso_med_ratio": (iso_n_med / iso_m_med) if iso_m_med > 0 else float("nan"),
            "bal_mem": bal_mem, "bal_non": bal_non,
            "aia_advantage": bal_mem - bal_non,
        })
    return out


def main() -> int:
    e10 = pd.read_csv(OUT / "10E_dp_grid_aia.csv")
    NOISE_P99 = float(np.percentile(np.abs(e10["aia_advantage"]), 99))
    print("=" * 78)
    print("Phase 10G - Worst-case (outlier) record AIA")
    print("=" * 78)
    print(f"NOISE_P99 = +{NOISE_P99:.4f}")
    print()

    # Identity positive control
    print("=" * 78)
    print("POSITIVE CONTROL: identity release (worst-case q should be >= full-set q=1.0)")
    print("=" * 78)
    id_rows = []
    for ds, sa in FOCUS_PAIRS:
        for seed in SEEDS:
            rs = worst_case_aia(ds, "identity", 1.0, seed, sa, Q_LEVELS, LADDER)
            id_rows.extend(rs)
    id_df = pd.DataFrame(id_rows)
    id_df.to_csv(OUT / "10G_identity_positive_control.csv", index=False)
    print(f"{'dataset':22s} {'attr':16s} {'q':>5s} {'n_sel':>6s} {'iso_bal(non/mem)':>16s} {'AIA_med':>10s}")
    for (ds, sa, q), sub in id_df.groupby(["dataset","sensitive_attr","q"]):
        med = sub["aia_advantage"].median()
        iso_bal = sub["iso_med_ratio"].median()
        print(f"{ds:22s} {sa:16s} {q:>5.2f} {int(sub['n_sel'].median()):>6d} {iso_bal:>16.3f} {med:>+10.3f}")

    # DP grid
    print("\n" + "=" * 78)
    print("DP GRID worst-case AIA")
    print("=" * 78)
    dp_rows = []
    total = len(FOCUS_PAIRS) * len(DP_GENERATORS) * len(EPSILONS) * len(SEEDS)
    i = 0
    t0 = time.time()
    for ds, sa in FOCUS_PAIRS:
        for gen in DP_GENERATORS:
            for eps in EPSILONS:
                for seed in SEEDS:
                    i += 1
                    rs = worst_case_aia(ds, gen, eps, seed, sa, Q_LEVELS, DP_GRID)
                    dp_rows.extend(rs)
                    if i % 30 == 0:
                        dt = time.time() - t0
                        eta = dt / i * (total - i)
                        print(f"  progress {i}/{total} ({100*i/total:.0f}%)  eta={eta/60:.0f}m", flush=True)
    dp_df = pd.DataFrame(dp_rows)
    dp_df.to_csv(OUT / "10G_worst_case_aia.csv", index=False)
    print(f"\nWrote {OUT / '10G_worst_case_aia.csv'} ({len(dp_df)} rows)")

    # Summary: median AIA per (generator, attr, q)
    print("\n" + "=" * 78)
    print("SUMMARY: median AIA per (generator, attr, q)  -  * = exceeds NOISE_P99")
    print("=" * 78)
    for gen in DP_GENERATORS:
        print(f"\n[{gen}]")
        print(f"  {'attr':16s} {'q=0.01':>10s} {'q=0.05':>10s} {'q=0.10':>10s} {'q=0.25':>10s} {'q=1.00':>10s}")
        for ds, sa in FOCUS_PAIRS:
            row = []
            for q in Q_LEVELS:
                sub = dp_df[(dp_df["generator"]==gen) & (dp_df["dataset"]==ds)
                              & (dp_df["sensitive_attr"]==sa) & (dp_df["q"]==q)]
                if not len(sub):
                    row.append("n/a")
                else:
                    med = sub["aia_advantage"].median()
                    row.append(f"{med:+.3f}{'*' if med > NOISE_P99 else ''}")
            print(f"  {sa:16s} {row[0]:>10s} {row[1]:>10s} {row[2]:>10s} {row[3]:>10s} {row[4]:>10s}")

    # Max cell + count over threshold
    print("\n" + "=" * 78)
    print("HITS ABOVE NOISE_P99 (single-cell max, per q)")
    print("=" * 78)
    print(f"{'q':>5s} {'max_AIA':>10s} {'n_cells>P99':>14s} {'n_cells_total':>15s}")
    for q in Q_LEVELS:
        sub = dp_df[dp_df["q"]==q]
        max_a = sub["aia_advantage"].max() if len(sub) else float("nan")
        n_hits = int((sub["aia_advantage"] > NOISE_P99).sum())
        n_total = len(sub)
        print(f"{q:>5.2f} {max_a:>+10.3f} {n_hits:>14d} {n_total:>15d}")

    # Isolation balance diagnostic: worst medians ratios
    print("\n" + "=" * 78)
    print("ISOLATION BALANCE: iso_med_ratio (non/mem) - want ~1.0")
    print("=" * 78)
    for q in Q_LEVELS:
        sub = dp_df[dp_df["q"]==q]
        if not len(sub): continue
        med = sub["iso_med_ratio"].median(); mn = sub["iso_med_ratio"].min(); mx = sub["iso_med_ratio"].max()
        pct_off = float((np.abs(np.log(sub["iso_med_ratio"].clip(lower=1e-9))) > np.log(1.10)).mean())
        print(f"  q={q:>4.2f}  ratio median={med:.3f}  range=[{mn:.3f}, {mx:.3f}]  frac >10% off = {pct_off:.2%}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
