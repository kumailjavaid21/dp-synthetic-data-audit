"""Phase 11 Track C - Approximate-memorization ladder (5 spike types).

Extension of 10F: keep the same 1-NN member-vs-nonmember AIA protocol, but
build the "leaked" spike records with five different constructions, from
exact copies to indirect signals.

Spike types:
  1. exact-duplicate         : X_leak = X_mem[:n]                 (== 10F)
  2. near-duplicate          : X_leak = X_mem + N(0, sigma), clipped
  3. partial-record          : 50% non-sensitive features from member,
                                50% from base synth (per-record random)
  4. sensitive-attribute-only: X from base synth, y from member
  5. feature-subset          : top ceil(d/3) features by MI(with sensitive)
                                copied from member, rest from base synth

Base generator : dp_aim @ eps=1.0
Focus pairs    : same six as 10F (2 x uci_adult, 2 x uci_bank_marketing, 2 x acs_pums)
Seeds          : [11, 22, 33, 44, 55]
Spike frac p   : [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
N_MATCH        : 5000

Validation gates (must pass before believing the ladder):
  - For every spike type at p=0 -> median AIA <= +0.01
  - exact-duplicate p=1 median must match 10F identity_ref within +/- 0.05
  - exact-duplicate must be monotone in p (per (ds, attr))
  - approximate types: report monotonicity but do not require it
  - If exact-duplicate does NOT reproduce the 10F 5-10% floor, STOP and
    declare the harness misconfigured.

Detection floor = smallest p at which median AIA > NOISE_P99 = +0.0323.

ASCII only in prints. Majority baseline reported. Balanced accuracy used.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.feature_selection import mutual_info_classif

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
from dp_tabaudit.datasets import get_dataset

OUT     = REPO / "outputs_v2" / "exhibits_8b"
DP_GRID = REPO / "outputs_v2" / "grid"

FOCUS_PAIRS = [
    ("uci_adult",          "marital-status"),
    ("uci_adult",          "sex"),
    ("uci_bank_marketing", "age"),
    ("uci_bank_marketing", "education"),
    ("acs_pums",           "AGEP"),
    ("acs_pums",           "DIS"),
]
SEEDS         = [11, 22, 33, 44, 55]
N_MATCH       = 5000
LEAK_FRACS    = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
BASE_GEN      = "dp_aim"
EPS           = 1.0
NOISE_P99     = 0.0323
NEAR_SIGMA    = 0.05   # fraction of per-feature range for near-duplicate noise

# 10F reference floors (must reproduce for exact-duplicate)
FLOOR_10F = {
    ("uci_adult",          "marital-status"): 0.10,
    ("uci_adult",          "sex"):            0.10,
    ("uci_bank_marketing", "age"):            0.05,
    ("uci_bank_marketing", "education"):      0.05,
    ("acs_pums",           "AGEP"):           0.05,
    ("acs_pums",           "DIS"):            0.10,
}
IDENTITY_10F = {
    "marital-status": 0.576,
    "sex":            0.309,
    "age":            0.677,
    "education":      0.760,
    "AGEP":           0.656,
    "DIS":            0.346,
}

SPIKE_TYPES = ["exact-duplicate", "near-duplicate", "partial-record",
                "sensitive-attribute-only", "feature-subset"]


# ---------------------------------------------------------------------------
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


_split_cache: dict = {}
def load_splits(ds, seed):
    if ds not in _split_cache:
        d = get_dataset(ds)
        _split_cache[ds] = (d.load_train(), d.load_test())
    tr, te = _split_cache[ds]
    n = min(N_MATCH, len(tr), len(te))
    return (tr.sample(n=n, random_state=seed).reset_index(drop=True),
             te.sample(n=n, random_state=seed).reset_index(drop=True))


# ---------------------------------------------------------------------------
# Spike constructions
# ---------------------------------------------------------------------------
def build_spike(spike_type: str, n_leak: int,
                 X_mem: np.ndarray, y_mem: np.ndarray,
                 X_base: np.ndarray, y_base: np.ndarray,
                 mi_scores: np.ndarray | None,
                 rng: np.random.Generator,
                 feat_lo: np.ndarray, feat_hi: np.ndarray,
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Return (X_leak, y_leak) of size (n_leak, d).

    For spike types that need base rows to fill in, we sample WITHOUT
    replacement from X_base (base synth pool). base_pool must have >= n_leak.
    """
    if n_leak == 0:
        return (np.empty((0, X_mem.shape[1]), dtype=np.float32),
                 np.empty((0,), dtype=y_mem.dtype))
    d = X_mem.shape[1]
    X_leak = np.zeros((n_leak, d), dtype=np.float32)
    y_leak = np.zeros(n_leak, dtype=y_mem.dtype)

    if spike_type == "exact-duplicate":
        X_leak = X_mem[:n_leak].astype(np.float32).copy()
        y_leak = y_mem[:n_leak].copy()

    elif spike_type == "near-duplicate":
        base_pos = X_mem[:n_leak].astype(np.float32).copy()
        rng_arr = feat_hi - feat_lo
        noise = rng.normal(loc=0.0, scale=1.0, size=base_pos.shape).astype(np.float32) \
                    * (NEAR_SIGMA * rng_arr)[None, :]
        X_leak = np.clip(base_pos + noise, feat_lo[None, :], feat_hi[None, :])
        y_leak = y_mem[:n_leak].copy()

    elif spike_type == "partial-record":
        # per-record random 50% of features from member, rest from a random base row
        if len(X_base) < n_leak:
            base_pick = rng.integers(0, len(X_base), size=n_leak)
        else:
            base_pick = rng.choice(len(X_base), size=n_leak, replace=False)
        X_base_pick = X_base[base_pick].astype(np.float32)
        mem_pick    = X_mem[:n_leak].astype(np.float32)
        k = max(1, d // 2)
        for i in range(n_leak):
            member_feats = rng.choice(d, size=k, replace=False)
            mask = np.zeros(d, dtype=bool); mask[member_feats] = True
            X_leak[i, mask]  = mem_pick[i, mask]
            X_leak[i, ~mask] = X_base_pick[i, ~mask]
        y_leak = y_mem[:n_leak].copy()

    elif spike_type == "sensitive-attribute-only":
        # features from base synth (random rows), label from member
        if len(X_base) < n_leak:
            base_pick = rng.integers(0, len(X_base), size=n_leak)
        else:
            base_pick = rng.choice(len(X_base), size=n_leak, replace=False)
        X_leak = X_base[base_pick].astype(np.float32).copy()
        y_leak = y_mem[:n_leak].copy()

    elif spike_type == "feature-subset":
        assert mi_scores is not None
        k = int(np.ceil(d / 3.0))
        top_feats = np.argsort(mi_scores)[-k:]  # top-k highest MI
        mask = np.zeros(d, dtype=bool); mask[top_feats] = True
        if len(X_base) < n_leak:
            base_pick = rng.integers(0, len(X_base), size=n_leak)
        else:
            base_pick = rng.choice(len(X_base), size=n_leak, replace=False)
        X_base_pick = X_base[base_pick].astype(np.float32)
        mem_pick    = X_mem[:n_leak].astype(np.float32)
        X_leak[:, mask]  = mem_pick[:, mask]
        X_leak[:, ~mask] = X_base_pick[:, ~mask]
        y_leak = y_mem[:n_leak].copy()

    else:
        raise ValueError(f"unknown spike_type {spike_type}")

    return X_leak, y_leak


# ---------------------------------------------------------------------------
def spiked_aia(ds: str, seed: int, sensitive_attr: str,
                spike_type: str, p: float,
                mi_cache: dict) -> dict | None:
    synth_path = DP_GRID / ds / BASE_GEN / f"eps{EPS}" / f"seed{seed}" / "synth.csv"
    if not synth_path.exists():
        return {"skipped": f"missing synth {synth_path}"}
    synth_full = pd.read_csv(synth_path)
    tr_sub, te_sub = load_splits(ds, seed)

    lab_mem = _resolve_attr(tr_sub, sensitive_attr)
    lab_non = _resolve_attr(te_sub, sensitive_attr)
    lab_syn_full = _resolve_attr(synth_full, sensitive_attr)
    if lab_mem is None or lab_non is None or lab_syn_full is None:
        return {"skipped": "no labels"}
    y_mem, drop_cols = lab_mem
    y_non, _         = lab_non
    y_syn_full, _    = lab_syn_full

    common = [c for c in tr_sub.columns
               if c in te_sub.columns and c in synth_full.columns
               and c not in drop_cols
               and str(c).lower() not in {"target","target_bin","label","y"}]
    X_mem = tr_sub[common].astype(np.float32).to_numpy()
    X_non = te_sub[common].astype(np.float32).to_numpy()
    X_syn_full = synth_full[common].astype(np.float32).to_numpy()

    # per-feature training range for near-duplicate clipping
    feat_lo = np.minimum(X_mem.min(axis=0), X_syn_full.min(axis=0))
    feat_hi = np.maximum(X_mem.max(axis=0), X_syn_full.max(axis=0))

    # MI cache keyed by (ds, sensitive_attr, seed) - depends on X_mem/y_mem
    mi_key = (ds, sensitive_attr, seed)
    mi_scores = mi_cache.get(mi_key)
    if mi_scores is None and spike_type == "feature-subset":
        try:
            mi_scores = mutual_info_classif(X_mem, y_mem, random_state=seed,
                                             discrete_features="auto", n_neighbors=3)
        except Exception:
            mi_scores = np.zeros(X_mem.shape[1])
        mi_cache[mi_key] = mi_scores

    n_leak = int(round(p * N_MATCH))
    n_base = N_MATCH - n_leak
    rng = np.random.default_rng(seed * 100003 + hash(spike_type) % 997)

    # base pool for filler AND for base rows in spike constructions
    if X_syn_full.shape[0] >= n_base + n_leak:
        base_pool_idx = rng.choice(X_syn_full.shape[0], size=n_base + n_leak, replace=False)
    else:
        base_pool_idx = rng.choice(X_syn_full.shape[0], size=n_base + n_leak, replace=True)
    X_base_pool = X_syn_full[base_pool_idx]
    y_base_pool = y_syn_full[base_pool_idx]

    # split base pool: first n_base for filler, remainder for spike-construction "base" rows
    X_filler = X_base_pool[:n_base]
    y_filler = y_base_pool[:n_base]
    X_base_for_spike = X_base_pool[n_base:]
    y_base_for_spike = y_base_pool[n_base:]

    X_leak, y_leak = build_spike(spike_type, n_leak,
                                  X_mem, y_mem,
                                  X_base_for_spike, y_base_for_spike,
                                  mi_scores, rng, feat_lo, feat_hi)

    X_syn = np.vstack([X_leak, X_filler]) if n_leak > 0 else X_filler
    y_syn = np.concatenate([y_leak, y_filler]) if n_leak > 0 else y_filler
    assert X_syn.shape[0] == N_MATCH, f"X_syn size {X_syn.shape[0]} != {N_MATCH}"
    if len(np.unique(y_syn)) < 2:
        return {"skipped": "degenerate y_syn"}

    bal_mem = float(balanced_accuracy_score(y_mem, _brute_1nn_predict(X_syn, y_syn, X_mem)))
    bal_non = float(balanced_accuracy_score(y_non, _brute_1nn_predict(X_syn, y_syn, X_non)))

    # majority baseline (per side)
    vals, cnts = np.unique(y_mem, return_counts=True)
    maj = vals[int(np.argmax(cnts))]
    maj_mem = float(balanced_accuracy_score(y_mem, np.full_like(y_mem, maj)))
    maj_non = float(balanced_accuracy_score(y_non, np.full_like(y_non, maj)))

    return {"n_leak": n_leak, "n_base": n_base,
             "n_mem": int(len(y_mem)), "n_non": int(len(y_non)),
             "n_classes_synth": int(len(np.unique(y_syn))),
             "bal_mem": bal_mem, "bal_non": bal_non,
             "aia_advantage": bal_mem - bal_non,
             "majority_baseline_mem": maj_mem,
             "majority_baseline_non": maj_non}


# ---------------------------------------------------------------------------
def main() -> int:
    print("=" * 78)
    print("Phase 11 Track C - Approximate-memorization ladder")
    print("=" * 78)
    print(f"base gen : {BASE_GEN}  eps={EPS}")
    print(f"spike types: {SPIKE_TYPES}")
    print(f"leak fractions: {LEAK_FRACS}")
    print(f"seeds: {SEEDS}")
    print(f"N_MATCH={N_MATCH}   NOISE_P99=+{NOISE_P99:.4f}")
    print()

    rows = []
    mi_cache: dict = {}
    total = len(FOCUS_PAIRS) * len(SPIKE_TYPES) * len(SEEDS) * len(LEAK_FRACS)
    i = 0
    t0 = time.time()
    for ds, sa in FOCUS_PAIRS:
        for spike_type in SPIKE_TYPES:
            for seed in SEEDS:
                for p in LEAK_FRACS:
                    i += 1
                    r = spiked_aia(ds, seed, sa, spike_type, p, mi_cache)
                    if r is None or "skipped" in r:
                        print(f"  ({i}/{total}) skip {ds}/{sa}/{spike_type}/seed={seed}/p={p}: "
                               f"{r.get('skipped','None') if r else 'None'}", flush=True)
                        continue
                    r.update({"dataset": ds, "base_generator": BASE_GEN, "seed": seed,
                              "sensitive_attr": sa, "spike_type": spike_type,
                              "leak_fraction": p})
                    rows.append(r)
                    if i % 40 == 0:
                        dt = time.time() - t0
                        eta = dt / i * (total - i)
                        print(f"  progress {i}/{total} ({100*i/total:.0f}%)  eta={eta/60:.1f}m", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "11TC_ladder.csv", index=False)
    print(f"\nWrote {OUT / '11TC_ladder.csv'} ({len(df)} rows, runtime {(time.time()-t0)/60:.1f}m)")

    # -----------------------------------------------------------------
    # SANITY 1: p=0 must be small for every spike type
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("SANITY 1: p=0 median AIA must be <= +0.010 (every spike type)")
    print("=" * 78)
    bad = 0
    print(f"  {'spike':26s} {'dataset':22s} {'attr':16s} {'p=0_med':>10s}")
    for st in SPIKE_TYPES:
        for (ds, sa), sub in df[(df["spike_type"] == st) & (df["leak_fraction"] == 0.0)].groupby(
                ["dataset","sensitive_attr"]):
            m = float(sub["aia_advantage"].median())
            flag = "" if abs(m) <= 0.010 else " <-- BAD"
            if abs(m) > 0.010: bad += 1
            print(f"  {st:26s} {ds:22s} {sa:16s} {m:>+10.4f}{flag}")
    print(f"  bad p=0 cells: {bad}")

    # -----------------------------------------------------------------
    # SANITY 2: exact-duplicate p=1 must match 10F identity within +/- 0.05
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("SANITY 2: exact-duplicate @ p=1 vs 10F identity reference "
           "(must match within +/- 0.05)")
    print("=" * 78)
    print(f"  {'dataset':22s} {'attr':16s} {'p=1_med':>10s} {'id_10F':>10s} {'delta':>10s}")
    ed_p1_bad = 0
    for (ds, sa), sub in df[(df["spike_type"] == "exact-duplicate") & (df["leak_fraction"] == 1.0)].groupby(
            ["dataset","sensitive_attr"]):
        m = float(sub["aia_advantage"].median())
        ref = IDENTITY_10F.get(sa, float("nan"))
        d = m - ref
        flag = "" if abs(d) <= 0.05 else " <-- BAD"
        if abs(d) > 0.05: ed_p1_bad += 1
        print(f"  {ds:22s} {sa:16s} {m:>+10.3f} {ref:>+10.3f} {d:>+10.3f}{flag}")
    print(f"  bad exact-dup p=1 cells: {ed_p1_bad}")

    # -----------------------------------------------------------------
    # SANITY 3: monotonicity per (spike_type, ds, attr)
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("SANITY 3: monotonicity of median AIA in p (required for exact-dup)")
    print("=" * 78)
    ed_nonmono = 0
    print(f"  {'spike':26s} {'dataset':22s} {'attr':16s} {'non-mono steps':>14s}")
    for st in SPIKE_TYPES:
        for (ds, sa), sub in df[df["spike_type"] == st].groupby(
                ["dataset","sensitive_attr"]):
            by_p = sub.groupby("leak_fraction")["aia_advantage"].median().sort_index()
            vals = by_p.to_numpy()
            diffs = np.diff(vals)
            nm = int((diffs < -0.005).sum())
            if st == "exact-duplicate" and nm > 0:
                ed_nonmono += 1
            print(f"  {st:26s} {ds:22s} {sa:16s} {nm:>14d}"
                   + (" <-- BAD (exact-dup)" if (st == "exact-duplicate" and nm > 0) else ""))
    print(f"  exact-dup non-monotone triples: {ed_nonmono}")

    # -----------------------------------------------------------------
    # HARNESS GATE: exact-duplicate must reproduce 10F 5-10% floor
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("HARNESS GATE: exact-duplicate must reproduce 10F 5-10% detection floor")
    print("=" * 78)
    floor_rows = []
    for (ds, sa), sub in df[df["spike_type"] == "exact-duplicate"].groupby(
            ["dataset","sensitive_attr"]):
        by_p = sub.groupby("leak_fraction")["aia_advantage"].median().sort_index()
        floor = None
        for p, med in by_p.items():
            if med > NOISE_P99:
                floor = p; break
        floor_rows.append({"dataset": ds, "sensitive_attr": sa,
                            "detection_floor": floor,
                            "10F_floor": FLOOR_10F.get((ds, sa), float("nan"))})
        floor_s = f"{floor*100:.0f}%" if floor is not None else ">100%"
        print(f"  {ds:22s} {sa:16s} 11TC_floor={floor_s:>10s}   10F_floor={FLOOR_10F.get((ds,sa),float('nan'))*100:.0f}%")
    floor_df = pd.DataFrame(floor_rows)
    match = int(sum(1 for r in floor_rows
                      if r["detection_floor"] is not None
                      and abs(r["detection_floor"] - r["10F_floor"]) <= 0.05))
    print(f"  matched 10F within +/- 0.05: {match}/{len(floor_rows)}")
    harness_ok = (match >= len(floor_rows) - 1) and (ed_nonmono == 0) and (ed_p1_bad == 0)
    print(f"  HARNESS GATE: {'PASS' if harness_ok else 'FAIL'}")
    if not harness_ok:
        print("\n  ABORT interpretation of approximate spikes - exact-duplicate")
        print("  reference does not reproduce 10F. Debug harness first.")

    # -----------------------------------------------------------------
    # DETECTION FLOORS per (spike_type, ds, attr) + comparison table
    # -----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("DETECTION FLOORS per spike type")
    print("=" * 78)
    all_floors = []
    for st in SPIKE_TYPES:
        for (ds, sa), sub in df[df["spike_type"] == st].groupby(
                ["dataset","sensitive_attr"]):
            by_p = sub.groupby("leak_fraction")["aia_advantage"].median().sort_index()
            floor = None
            for p, med in by_p.items():
                if med > NOISE_P99:
                    floor = p; break
            all_floors.append({"spike_type": st, "dataset": ds,
                                "sensitive_attr": sa, "detection_floor": floor})
    all_floors_df = pd.DataFrame(all_floors)
    all_floors_df.to_csv(OUT / "11TC_detection_floors.csv", index=False)

    # Pivot table
    pivot = all_floors_df.copy()
    pivot["key"] = pivot["dataset"] + " / " + pivot["sensitive_attr"]
    pt = pivot.pivot(index="key", columns="spike_type", values="detection_floor")
    print(f"\n  {'dataset / attr':40s} " +
           " ".join(f"{st:>26s}" for st in SPIKE_TYPES))
    for key, row in pt.iterrows():
        parts = []
        for st in SPIKE_TYPES:
            v = row.get(st)
            parts.append(">100%".rjust(26) if v is None or pd.isna(v) else f"{int(v*100):>25d}%")
        print(f"  {key:40s} " + " ".join(parts))

    # Full per-p median AIA table per spike (compact)
    print("\n" + "=" * 78)
    print("MEDIAN AIA by (spike_type, dataset, attr, p)")
    print("=" * 78)
    med_rows = []
    for st in SPIKE_TYPES:
        print(f"\n[spike: {st}]")
        print(f"  {'dataset / attr':40s} " +
               " ".join(f"{p:>7.2f}" for p in LEAK_FRACS))
        for (ds, sa), sub in df[df["spike_type"] == st].groupby(
                ["dataset","sensitive_attr"]):
            by_p = sub.groupby("leak_fraction")["aia_advantage"].median().sort_index()
            key = f"{ds} / {sa}"
            print(f"  {key:40s} " +
                   " ".join(f"{by_p.get(p,float('nan')):>+7.3f}" for p in LEAK_FRACS))
            for p in LEAK_FRACS:
                med_rows.append({"spike_type": st, "dataset": ds,
                                  "sensitive_attr": sa, "leak_fraction": p,
                                  "median_aia": float(by_p.get(p, float("nan")))})
    pd.DataFrame(med_rows).to_csv(OUT / "11TC_median_ladder.csv", index=False)
    print(f"\nWrote {OUT / '11TC_detection_floors.csv'}, "
           f"{OUT / '11TC_median_ladder.csv'}")

    # Summary
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"  harness gate     : {'PASS' if harness_ok else 'FAIL'}")
    print(f"  spike types      : {SPIKE_TYPES}")
    print(f"  focus pairs      : {len(FOCUS_PAIRS)}")
    print(f"  seeds            : {len(SEEDS)}")
    print(f"  p values         : {LEAK_FRACS}")
    print(f"  total cells      : {len(df)}")
    print(f"  runtime          : {(time.time()-t0)/60:.1f} min")
    return 0 if harness_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
