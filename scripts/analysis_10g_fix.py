"""Phase 10G-FIX - repair identity positive control.

10G's identity rung used a 5000-cap RANDOM X_syn drawn from synth (which for
identity = real_train). That means the attacker's training data did not
contain the specific worst-case member records being attacked. Result: identity
AIA only +0.04 to +0.15, not the +0.61 of true identity release.

FIX (identity rung only): build X_syn from the full member set, guaranteeing
that every selected worst-case member is in the attacker's training data.
That is what identity release actually publishes.

For non-identity generators the existing 10G convention was correct (synth
rows are synthetic, not real; X_syn = 5000-cap random draw from synth) - do
NOT re-run those.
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
LADDER = REPO / "outputs_v2_ladder" / "grid"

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


def _brute_1nn_predict(X_syn, y_syn, X_query, batch=500):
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


def _isolation_5nn(X, batch=256):
    n = X.shape[0]
    iso = np.empty(n, dtype=np.float32)
    X_sq = (X * X).sum(axis=1)
    for i in range(0, n, batch):
        j = min(i + batch, n)
        q = X[i:j]
        q_sq = (q * q).sum(axis=1, keepdims=True)
        dist = q_sq + X_sq[None, :] - 2 * (q @ X.T)
        for r in range(j - i):
            dist[r, i + r] = np.inf
        dist = np.maximum(dist, 0)
        sorted5 = np.partition(dist, kth=4, axis=1)[:, :5]
        iso[i:j] = np.sqrt(sorted5[:, 4])
    return iso


def _quantile_match(iso_mem_sel, iso_non, top_idx_mem):
    order_non = np.argsort(iso_non)
    iso_non_sorted = iso_non[order_non]
    used = np.zeros(len(iso_non), dtype=bool)
    chosen = np.empty(len(top_idx_mem), dtype=np.int64)
    for k in range(len(top_idx_mem)):
        target = iso_mem_sel[k]
        pos = int(np.searchsorted(iso_non_sorted, target))
        left, right = pos - 1, pos
        while True:
            if right < len(iso_non_sorted) and not used[order_non[right]]:
                pick = order_non[right]; used[pick] = True; chosen[k] = pick; break
            if left >= 0 and not used[order_non[left]]:
                pick = order_non[left]; used[pick] = True; chosen[k] = pick; break
            if right >= len(iso_non_sorted) and left < 0:
                remaining = np.where(~used)[0]
                if len(remaining) == 0:
                    raise RuntimeError("ran out of non-members")
                pick = order_non[remaining[0]]; used[pick] = True; chosen[k] = pick; break
            left -= 1; right += 1
    return chosen


def identity_worst_case_fixed(ds, seed, sensitive_attr, q_levels):
    """Identity worst-case AIA with X_syn = full member set.
    Ensures every selected worst-case member is in the attacker's training data.
    """
    tr_sub, te_sub = load_splits(ds, seed)
    lab_mem = _resolve_attr(tr_sub, sensitive_attr)
    lab_non = _resolve_attr(te_sub, sensitive_attr)
    if lab_mem is None or lab_non is None: return []
    y_mem, drop_cols = lab_mem
    y_non, _         = lab_non

    common_cols = [c for c in tr_sub.columns
                    if c in te_sub.columns
                    and c not in drop_cols
                    and str(c).lower() not in {"target","target_bin","label","y"}]
    X_mem = tr_sub[common_cols].astype(np.float32).to_numpy()
    X_non = te_sub[common_cols].astype(np.float32).to_numpy()

    # X_syn = full member set (identity release publishes ALL member rows).
    X_syn = X_mem.copy(); y_syn = y_mem.copy()
    # Assertion: every member index is in the X_syn source (trivially true here)
    # More formally: for identity, X_syn is derived from X_mem so every selected
    # member index is in X_syn's source. Verify explicitly.
    assert X_syn.shape[0] == X_mem.shape[0], "X_syn must contain all members for identity"

    if len(np.unique(y_syn)) < 2: return []

    iso_mem = _isolation_5nn(X_mem)
    iso_non = _isolation_5nn(X_non)

    pred_mem_all = _brute_1nn_predict(X_syn, y_syn, X_mem)
    pred_non_all = _brute_1nn_predict(X_syn, y_syn, X_non)

    order_mem = np.argsort(-iso_mem)
    out = []
    for q in q_levels:
        if q >= 0.999:
            sel_mem = np.arange(len(iso_mem))
            sel_non = np.arange(len(iso_non))
        else:
            n_sel = max(2, int(round(q * len(iso_mem))))
            sel_mem = order_mem[:n_sel]
            iso_mem_sel = iso_mem[sel_mem]
            sel_non = _quantile_match(iso_mem_sel, iso_non, sel_mem)
        assert len(sel_mem) == len(sel_non)
        # Verify the acceptance criterion: selected members are in X_syn source
        # Since X_syn = X_mem for identity, every member index is by construction in.
        # Explicit check on the FIRST call only
        assert set(sel_mem.tolist()).issubset(set(range(X_syn.shape[0]))), \
            "selected member indices must be in X_syn source"

        iso_m_med = float(np.median(iso_mem[sel_mem])); iso_n_med = float(np.median(iso_non[sel_non]))
        y_mem_sel = y_mem[sel_mem]; pred_mem_sel = pred_mem_all[sel_mem]
        y_non_sel = y_non[sel_non]; pred_non_sel = pred_non_all[sel_non]
        try:
            bal_mem = float(balanced_accuracy_score(y_mem_sel, pred_mem_sel))
            bal_non = float(balanced_accuracy_score(y_non_sel, pred_non_sel))
        except Exception:
            bal_mem, bal_non = float("nan"), float("nan")
        out.append({
            "dataset": ds, "generator": "identity", "seed": seed,
            "sensitive_attr": sensitive_attr, "q": q, "n_sel": int(len(sel_mem)),
            "iso_mem_med": iso_m_med, "iso_non_med": iso_n_med,
            "iso_med_ratio": (iso_n_med / iso_m_med) if iso_m_med > 0 else float("nan"),
            "bal_mem": bal_mem, "bal_non": bal_non,
            "aia_advantage": bal_mem - bal_non,
        })
    return out


def main():
    print("=" * 78)
    print("Phase 10G-FIX - identity worst-case with X_syn = full member set")
    print("=" * 78)
    e10 = pd.read_csv(OUT / "10E_dp_grid_aia.csv")
    NOISE_P99 = float(np.percentile(np.abs(e10["aia_advantage"]), 99))
    print(f"NOISE_P99 = +{NOISE_P99:.4f}")
    print()

    rows = []
    t0 = time.time()
    for ds, sa in FOCUS_PAIRS:
        for seed in SEEDS:
            rs = identity_worst_case_fixed(ds, seed, sa, Q_LEVELS)
            rows.extend(rs)
        print(f"  {ds:22s} {sa:16s} done ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "10G_identity_positive_control_FIXED.csv", index=False)
    print(f"\nWrote {OUT / '10G_identity_positive_control_FIXED.csv'} ({len(df)} rows)")

    # Report medians per (attr, q)
    print("\n" + "=" * 78)
    print("REPAIRED IDENTITY WORST-CASE AIA (median across seeds, X_syn = full member set)")
    print("=" * 78)
    print(f"  {'attr':16s} {'q=0.01':>10s} {'q=0.05':>10s} {'q=0.10':>10s} {'q=0.25':>10s} {'q=1.00':>10s}")
    for ds, sa in FOCUS_PAIRS:
        row = []
        for q in Q_LEVELS:
            sub = df[(df["dataset"]==ds) & (df["sensitive_attr"]==sa) & (df["q"]==q)]
            med = sub["aia_advantage"].median() if len(sub) else float("nan")
            row.append(f"{med:+.3f}")
        print(f"  {sa:16s} {row[0]:>10s} {row[1]:>10s} {row[2]:>10s} {row[3]:>10s} {row[4]:>10s}")

    # Before/after side-by-side using the old 10G identity CSV
    print("\n" + "=" * 78)
    print("BEFORE vs AFTER (median AIA across 5 seeds)")
    print("=" * 78)
    old = pd.read_csv(OUT / "10G_identity_positive_control.csv")
    print(f"{'attr':16s} {'q':>5s}  {'OLD_med':>10s}  {'NEW_med':>10s}  {'delta':>10s}")
    for ds, sa in FOCUS_PAIRS:
        for q in Q_LEVELS:
            o = old[(old["dataset"]==ds) & (old["sensitive_attr"]==sa) & (old["q"]==q)]["aia_advantage"].median()
            n = df[(df["dataset"]==ds) & (df["sensitive_attr"]==sa) & (df["q"]==q)]["aia_advantage"].median()
            print(f"{sa:16s} {q:>5.2f}  {o:>+10.3f}  {n:>+10.3f}  {n-o:>+10.3f}")

    # Pooled acceptance criterion
    pool_med = df["aia_advantage"].median()
    pool_by_q = df.groupby("q")["aia_advantage"].median()
    print(f"\nPooled repaired identity AIA median across all (attr, seed, q): {pool_med:+.3f}")
    print("Per q:")
    for q, m in pool_by_q.items():
        marker = "PASS" if m > 0.30 else "MARGINAL"
        print(f"  q={q:>4.2f}  median AIA = {m:+.3f}   {marker}")

    if pool_med >= 0.50:
        print("\n>>> ACCEPTANCE: identity worst-case AIA now large (>= 0.50 pooled median).")
        print(">>> The 10G DP-grid nulls stand as-is. No re-run needed.")
    elif pool_med >= 0.30:
        print("\n>>> ACCEPTANCE: identity worst-case AIA now respectable (>= 0.30 pooled median).")
    else:
        print("\n>>> STILL NOT LARGE - inspect construction")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
