"""Phase 10H - Low-coverage / confidence-thresholded AIA.

Question: does restricting to the attacker's most confident predictions reveal
leakage the average hides? (Analogue of TPR@lowFPR, Carlini et al. 2022.)

Reuse 10E setup: 1-NN attacker on synth. For each target record record its
distance to its nearest synthetic neighbour (d_nn). At each q level,
select the q fraction with SMALLEST d_nn (highest attacker confidence)
independently within members and within non-members, then compute AIA on
those subsets. Both subsets are the same size (coverage-matched, not
distance-matched - we report the member/non-member d_nn medians so a
large gap there is itself a membership signal).

Positive control: identity at q=0.01 must show large AIA. If not, stop.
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
EPSILONS = [0.5, 1.0, 2.0, 3.0, 5.0]
DP_GENERATORS = ["dp_aim", "mst", "dp_ctgan", "dp_diffusion", "dp_privbayes", "pate_gan"]


def _brute_1nn_predict_with_dist(X_syn: np.ndarray, y_syn: np.ndarray,
                                     X_query: np.ndarray, batch: int = 500):
    """Return (preds, nearest-neighbour distances)."""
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
        # d_nn = sqrt(min-dist), clip negatives from fp
        min_d = np.take_along_axis(dist, idx[:, None], axis=1).ravel()
        d_nn[i:j]  = np.sqrt(np.maximum(min_d, 0))
    return preds, d_nn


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


def low_coverage_aia(ds: str, gen: str, eps: float, seed: int,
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

    is_identity = (gen == "identity")
    KNN_CAP = 5000
    rng = np.random.default_rng(seed)
    if is_identity:
        X_syn = X_mem.copy(); y_syn = y_mem.copy()
    else:
        if X_syn.shape[0] > KNN_CAP:
            idx = rng.choice(X_syn.shape[0], size=KNN_CAP, replace=False)
            X_syn = X_syn[idx]; y_syn = y_syn[idx]
    if X_syn.shape[0] < 2 or len(np.unique(y_syn)) < 2: return []

    pred_mem, d_mem = _brute_1nn_predict_with_dist(X_syn, y_syn, X_mem)
    pred_non, d_non = _brute_1nn_predict_with_dist(X_syn, y_syn, X_non)

    # Sort ASC by d_nn (smallest = most confident)
    order_mem = np.argsort(d_mem)
    order_non = np.argsort(d_non)

    out = []
    for q in q_levels:
        if q >= 0.999:
            sel_mem = np.arange(len(d_mem))
            sel_non = np.arange(len(d_non))
        else:
            n_sel = max(2, int(round(q * len(d_mem))))
            sel_mem = order_mem[:n_sel]
            sel_non = order_non[:n_sel]
        assert len(sel_mem) == len(sel_non)
        y_mem_sel = y_mem[sel_mem]; pred_mem_sel = pred_mem[sel_mem]
        y_non_sel = y_non[sel_non]; pred_non_sel = pred_non[sel_non]
        try:
            bal_mem = float(balanced_accuracy_score(y_mem_sel, pred_mem_sel))
            bal_non = float(balanced_accuracy_score(y_non_sel, pred_non_sel))
        except Exception:
            bal_mem, bal_non = float("nan"), float("nan")
        out.append({
            "dataset": ds, "generator": gen, "epsilon": eps, "seed": seed,
            "sensitive_attr": sensitive_attr, "q": q, "n_sel": int(len(sel_mem)),
            "d_nn_mem_med": float(np.median(d_mem[sel_mem])),
            "d_nn_non_med": float(np.median(d_non[sel_non])),
            "bal_mem": bal_mem, "bal_non": bal_non,
            "aia_advantage": bal_mem - bal_non,
        })
    return out


def main() -> int:
    e10 = pd.read_csv(OUT / "10E_dp_grid_aia.csv")
    NOISE_P99 = float(np.percentile(np.abs(e10["aia_advantage"]), 99))
    print("=" * 78)
    print("Phase 10H - Low-coverage / confidence-thresholded AIA")
    print("=" * 78)
    print(f"NOISE_P99 = +{NOISE_P99:.4f}")
    print()

    # Positive controls: identity + nonprivate_ctgan
    print("=" * 78)
    print("POSITIVE CONTROL: identity + nonprivate_ctgan (identity q=0.01 must be LARGE)")
    print("=" * 78)
    id_rows = []
    for ds, sa in FOCUS_PAIRS:
        for gen in ("identity","nonprivate_ctgan"):
            for seed in SEEDS:
                id_rows.extend(low_coverage_aia(ds, gen, 1.0, seed, sa, Q_LEVELS, LADDER))
    id_df = pd.DataFrame(id_rows)
    id_df.to_csv(OUT / "10H_ladder_positive_control.csv", index=False)
    for gen in ("identity","nonprivate_ctgan"):
        print(f"\n[{gen}]")
        print(f"  {'attr':16s} {'q=0.01':>10s} {'q=0.05':>10s} {'q=0.10':>10s} {'q=0.25':>10s} {'q=1.00':>10s}")
        for ds, sa in FOCUS_PAIRS:
            row = []
            for q in Q_LEVELS:
                sub = id_df[(id_df["generator"]==gen) & (id_df["dataset"]==ds)
                              & (id_df["sensitive_attr"]==sa) & (id_df["q"]==q)]
                med = sub["aia_advantage"].median() if len(sub) else float("nan")
                row.append(f"{med:+.3f}")
            print(f"  {sa:16s} {row[0]:>10s} {row[1]:>10s} {row[2]:>10s} {row[3]:>10s} {row[4]:>10s}")

    # Check identity q=0.01 must be large
    id_q01 = id_df[(id_df["generator"]=="identity") & (id_df["q"]==0.01)]
    id_med = id_q01["aia_advantage"].median()
    print(f"\nIdentity q=0.01 AIA median (pooled): {id_med:+.3f}")
    if id_med < 0.05:
        print("--> POSITIVE CONTROL FAILED - identity at q=0.01 not large. Stopping.")
        return 1
    else:
        print("--> POSITIVE CONTROL PASSED.")

    # DP grid
    print("\n" + "=" * 78)
    print("DP GRID low-coverage AIA")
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
                    dp_rows.extend(low_coverage_aia(ds, gen, eps, seed, sa, Q_LEVELS, DP_GRID))
                    if i % 30 == 0:
                        dt = time.time() - t0
                        eta = dt / i * (total - i)
                        print(f"  progress {i}/{total} ({100*i/total:.0f}%)  eta={eta/60:.0f}m", flush=True)
    dp_df = pd.DataFrame(dp_rows)
    dp_df.to_csv(OUT / "10H_low_coverage_aia.csv", index=False)
    print(f"\nWrote {OUT / '10H_low_coverage_aia.csv'} ({len(dp_df)} rows)")

    # Summary: median AIA per (generator, attr, q) with * marker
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

    # Hits above NOISE_P99 at q=0.01 and q=0.05 specifically
    print("\n" + "=" * 78)
    print("HITS ABOVE NOISE_P99 - focus on q=0.01 and q=0.05")
    print("=" * 78)
    for q_focus in [0.01, 0.05, 0.10, 1.00]:
        sub = dp_df[dp_df["q"] == q_focus]
        n_hits = int((sub["aia_advantage"] > NOISE_P99).sum())
        max_a = sub["aia_advantage"].max()
        print(f"  q={q_focus:>4.2f}  n_cells>P99 = {n_hits:3d}/{len(sub):3d} ({100*n_hits/max(len(sub),1):.1f}%)  max_AIA = {max_a:+.3f}")

    # d_nn balance diagnostic (membership signal in the confidence itself)
    print("\n" + "=" * 78)
    print("d_nn MEDIAN gap (member vs non-member) - large gap is itself a membership signal")
    print("=" * 78)
    for q in Q_LEVELS:
        sub = dp_df[dp_df["q"]==q]
        if not len(sub): continue
        gap = (sub["d_nn_non_med"] - sub["d_nn_mem_med"])
        gap_rel = gap / sub["d_nn_mem_med"].replace(0, np.nan)
        print(f"  q={q:>4.2f}  d_nn_gap median = {gap.median():+.4f}  relative gap median = {gap_rel.median():+.3%}  "
               f"frac cells with gap > 5% = {(gap_rel > 0.05).mean():.2%}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
