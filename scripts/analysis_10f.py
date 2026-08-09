"""Phase 10F - Detection-floor ladder.

Question: what is the smallest fraction of memorised records the AIA
instrument can detect?

For each (dataset, sensitive_attr) x seed x base_gen x leak_fraction p,
build a spiked synth: take the first n_leak = round(p * N_MATCH) member
rows, concat with (N_MATCH - n_leak) random rows from the base synth (cap
X_syn at N_MATCH to match 10E's KNN_CAP), then measure the 1-NN AIA.

Sanity checks:
  p=0 must reproduce the 10E number for that cell within +/- 0.01
  p=1.0 must show large AIA (comparable to identity calibration)
  monotonicity: median AIA non-decreasing in p

Non-ASCII in prints is banned (Windows cp1252 crashes on greek letters).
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
from dp_tabaudit.runners.grid_spec import SUBSAMPLE_DATASETS, ATTACK_EVAL_SUBSAMPLE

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
LEAK_FRACTIONS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0]
BASE_GENS = ["dp_aim", "nonprivate_ctgan"]

# Identity calibration values (from 10E v4 Phase A) - used for linear-prediction diagnostic
IDENTITY_AIA = {
    "marital-status": 0.576,
    "sex":            0.309,
    "age":            0.677,
    "education":      0.760,
    "AGEP":           0.656,
    "DIS":            0.346,
}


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


def _build_features(df: pd.DataFrame, drop_cols: list[str]) -> tuple[list[str], np.ndarray]:
    """Return (feature_cols, X) - drop sensitive attr + label-like cols."""
    feat = [c for c in df.columns if c not in drop_cols
             and str(c).lower() not in {"target","target_bin","label","y"}]
    return feat, df[feat].astype(np.float32).to_numpy()


def spiked_aia_one_cell(ds: str, base_gen: str, seed: int,
                          sensitive_attr: str, p: float) -> dict | None:
    # Base synth
    root = DP_GRID if base_gen.startswith("dp_") else LADDER
    eps_folder = "eps1.0"
    synth_path = root / ds / base_gen / eps_folder / f"seed{seed}" / "synth.csv"
    if not synth_path.exists():
        return {"skipped": f"missing synth {synth_path}"}
    synth_full = pd.read_csv(synth_path)

    # Splits
    tr_sub, te_sub = load_splits(ds, seed)

    # Labels
    lab_mem = _resolve_attr(tr_sub, sensitive_attr)
    lab_non = _resolve_attr(te_sub, sensitive_attr)
    lab_syn_full = _resolve_attr(synth_full, sensitive_attr)
    if lab_mem is None or lab_non is None or lab_syn_full is None:
        return {"skipped": "no labels"}
    y_mem,  drop_cols = lab_mem
    y_non, _          = lab_non
    y_syn_full, _     = lab_syn_full

    # Features: same set for members, non-members, synth (intersect + drop sensitive)
    common_cols = [c for c in tr_sub.columns
                    if c in te_sub.columns and c in synth_full.columns
                    and c not in drop_cols
                    and str(c).lower() not in {"target","target_bin","label","y"}]
    X_mem = tr_sub[common_cols].astype(np.float32).to_numpy()
    X_non = te_sub[common_cols].astype(np.float32).to_numpy()
    X_syn_full_arr = synth_full[common_cols].astype(np.float32).to_numpy()

    assert len(y_mem) == len(y_non), f"member/non-member size mismatch {len(y_mem)} vs {len(y_non)}"

    # Build spiked X_syn of size N_MATCH: first n_leak members + rest from base synth
    n_leak = int(round(p * N_MATCH))
    n_base = N_MATCH - n_leak
    rng = np.random.default_rng(seed)
    if n_base > 0:
        if X_syn_full_arr.shape[0] >= n_base:
            idx = rng.choice(X_syn_full_arr.shape[0], size=n_base, replace=False)
        else:
            idx = rng.choice(X_syn_full_arr.shape[0], size=n_base, replace=True)
        X_base = X_syn_full_arr[idx]; y_base = y_syn_full[idx]
    else:
        X_base = np.empty((0, X_mem.shape[1]), dtype=np.float32)
        y_base = np.empty((0,), dtype=y_syn_full.dtype)
    if n_leak > 0:
        X_leak = X_mem[:n_leak]; y_leak = y_mem[:n_leak]
    else:
        X_leak = np.empty((0, X_mem.shape[1]), dtype=np.float32)
        y_leak = np.empty((0,), dtype=y_mem.dtype)
    X_syn = np.vstack([X_leak, X_base])
    y_syn = np.concatenate([y_leak, y_base])

    # Assert total size invariant across p
    assert X_syn.shape[0] == N_MATCH, f"X_syn size {X_syn.shape[0]} != {N_MATCH}"

    if len(np.unique(y_syn)) < 2:
        return {"skipped": "degenerate y_syn"}

    bal_mem = float(balanced_accuracy_score(y_mem, _brute_1nn_predict(X_syn, y_syn, X_mem)))
    bal_non = float(balanced_accuracy_score(y_non, _brute_1nn_predict(X_syn, y_syn, X_non)))
    return {"n_leak": n_leak, "n_base": n_base,
             "n_mem": int(len(y_mem)), "n_non": int(len(y_non)),
             "n_classes_synth": int(len(np.unique(y_syn))),
             "bal_mem": bal_mem, "bal_non": bal_non,
             "aia_advantage": bal_mem - bal_non}


def main() -> int:
    # NOISE_P99 from existing 10E CSV
    e10 = pd.read_csv(OUT / "10E_dp_grid_aia.csv")
    NOISE_P99 = float(np.percentile(np.abs(e10["aia_advantage"]), 99))
    NOISE_MAX = float(e10["aia_advantage"].max())
    print("=" * 78)
    print("Phase 10F - Detection-floor ladder")
    print("=" * 78)
    print(f"NOISE_P99 = +{NOISE_P99:.4f}  (from |aia_advantage| across 840 DP grid cells)")
    print(f"NOISE_MAX = +{NOISE_MAX:.4f}  (single-cell outlier)")
    print(f"Detection threshold used throughout: |AIA| > NOISE_P99 = +{NOISE_P99:.4f}")
    print()

    rows = []
    total = len(FOCUS_PAIRS) * len(BASE_GENS) * len(SEEDS) * len(LEAK_FRACTIONS)
    i = 0
    t0 = time.time()
    for ds, sattr in FOCUS_PAIRS:
        for base_gen in BASE_GENS:
            for seed in SEEDS:
                for p in LEAK_FRACTIONS:
                    i += 1
                    r = spiked_aia_one_cell(ds, base_gen, seed, sattr, p)
                    if r is None or "skipped" in r:
                        print(f"  ({i}/{total}) skip {ds}/{base_gen}/seed={seed}/p={p}: "
                              f"{r.get('skipped', 'None') if r else 'None'}", flush=True)
                        continue
                    r.update({"dataset": ds, "base_generator": base_gen, "seed": seed,
                              "sensitive_attr": sattr, "leak_fraction": p})
                    rows.append(r)
                    if i % 30 == 0:
                        dt = time.time() - t0
                        eta = dt / i * (total - i)
                        print(f"  progress {i}/{total} ({100*i/total:.0f}%)  eta={eta/60:.0f}m", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "10F_detection_floor.csv", index=False)
    print(f"\nWrote {OUT / '10F_detection_floor.csv'} ({len(df)} rows)")

    # =================================================================
    # SANITY 1: p=0 must match 10E within +/- 0.01
    # =================================================================
    print("\n" + "=" * 78)
    print("SANITY 1: p=0.0 vs 10E DP grid (must match within +/- 0.01)")
    print("=" * 78)
    p0 = df[df["leak_fraction"] == 0.0]
    e10_key = e10.set_index(["dataset","generator","seed","sensitive_attr","epsilon"])
    mismatches = 0
    checked = 0
    for _, r in p0.iterrows():
        try:
            k = (r["dataset"], r["base_generator"], int(r["seed"]),
                  r["sensitive_attr"], 1.0)
            ref = e10_key.loc[k, "aia_advantage"]
            if isinstance(ref, pd.Series): ref = ref.iloc[0]
            diff = float(r["aia_advantage"]) - float(ref)
            if abs(diff) > 0.01:
                mismatches += 1
                if mismatches <= 5:
                    print(f"  MISMATCH {k}: 10F={r['aia_advantage']:+.4f}  10E={ref:+.4f}  diff={diff:+.4f}")
            checked += 1
        except KeyError:
            pass
    print(f"p=0.0 rows checked: {checked}, mismatches (>0.01): {mismatches}")
    if mismatches > checked * 0.1 and checked > 20:
        print("  --> HARNESS SUSPECT: more than 10% mismatch. Investigate before trusting the rest.")
    else:
        print("  --> p=0 harness consistent with 10E.")

    # =================================================================
    # SANITY 2: p=1.0 must be large
    # =================================================================
    print("\n" + "=" * 78)
    print("SANITY 2: p=1.0 must be large (comparable to identity calibration)")
    print("=" * 78)
    p1 = df[df["leak_fraction"] == 1.0]
    print(f"{'dataset':22s} {'base_gen':22s} {'attr':16s} med_AIA(p=1.0)   identity_ref")
    for (ds, bg, sa), sub in p1.groupby(["dataset","base_generator","sensitive_attr"]):
        med = sub["aia_advantage"].median()
        ref = IDENTITY_AIA.get(sa, float("nan"))
        print(f"{ds:22s} {bg:22s} {sa:16s} {med:+.3f}         {ref:+.3f}")

    # =================================================================
    # SANITY 3: monotonicity
    # =================================================================
    print("\n" + "=" * 78)
    print("SANITY 3: monotonicity of median AIA in leak_fraction p")
    print("=" * 78)
    for (ds, bg, sa), sub in df.groupby(["dataset","base_generator","sensitive_attr"]):
        by_p = sub.groupby("leak_fraction")["aia_advantage"].median()
        vals = by_p.sort_index().to_numpy()
        diffs = np.diff(vals)
        non_mono = int((diffs < -0.005).sum())
        if non_mono > 0:
            print(f"  NON-MONOTONE {ds}/{bg}/{sa}: {non_mono} p-step drops > 0.005")
            print(f"    values: {[f'{v:+.3f}' for v in vals]}")

    # =================================================================
    # DETECTION FLOOR per attribute + pooled
    # =================================================================
    print("\n" + "=" * 78)
    print("DETECTION FLOOR - smallest p whose median AIA exceeds NOISE_P99")
    print("=" * 78)
    print(f"NOISE_P99 threshold: +{NOISE_P99:.4f}")
    print()
    print(f"{'dataset':22s} {'base_gen':22s} {'attr':16s} detection_floor(smallest p)")
    floors = []
    for (ds, bg, sa), sub in df.groupby(["dataset","base_generator","sensitive_attr"]):
        by_p = sub.groupby("leak_fraction")["aia_advantage"].median().sort_index()
        floor = None
        for p, med in by_p.items():
            if med > NOISE_P99:
                floor = p; break
        floors.append({"dataset":ds, "base_generator":bg, "sensitive_attr":sa, "detection_floor":floor})
        floor_s = f"{floor*100:.2f}%" if floor is not None else ">100% (never crossed)"
        print(f"{ds:22s} {bg:22s} {sa:16s} {floor_s}")
    pd.DataFrame(floors).to_csv(OUT / "10F_detection_floors.csv", index=False)

    print("\nPooled per base_generator:")
    for bg in BASE_GENS:
        bg_floors = [f["detection_floor"] for f in floors if f["base_generator"]==bg and f["detection_floor"] is not None]
        if not bg_floors:
            print(f"  {bg:22s} pooled: no attribute crossed the noise floor")
            continue
        print(f"  {bg:22s} pooled: min floor = {min(bg_floors)*100:.2f}%   max floor = {max(bg_floors)*100:.2f}%")

    # =================================================================
    # LINEARITY DIAGNOSTIC (observed vs p*identity_AIA)
    # =================================================================
    print("\n" + "=" * 78)
    print("LINEARITY: observed median AIA vs linear prediction (p * identity_AIA)")
    print("=" * 78)
    for (ds, bg, sa), sub in df.groupby(["dataset","base_generator","sensitive_attr"]):
        if sa not in IDENTITY_AIA: continue
        ref = IDENTITY_AIA[sa]
        by_p = sub.groupby("leak_fraction")["aia_advantage"].median().sort_index()
        print(f"\n  {ds} / {bg} / {sa}   (identity_ref = {ref:+.3f})")
        print(f"    {'p':>6s} {'obs_med':>10s} {'predicted':>10s} {'obs/pred':>10s}")
        for p, obs in by_p.items():
            pred = p * ref
            ratio = obs / pred if pred > 1e-9 else float("nan")
            print(f"    {p:>6.3f} {obs:>+10.3f} {pred:>+10.3f} {ratio:>10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
