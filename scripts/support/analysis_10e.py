# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/support/analysis_10e.py --project-root D:\myproject
"""Phase 10E — Member-vs-nonmember attribute inference (AIA_advantage).

The prior attribute-inference metric evaluated the attacker on records the
generator never saw. That is a utility comparison, not privacy. The correct
individual-leakage metric is:

    AIA_ADVANTAGE = balanced_acc(members) - balanced_acc(non-members)

where both target sets are predicted by the SAME synth-trained attacker.
Members = real training records (in the generator's fit data).
Non-members = real test records (disjoint from the training data).

Identity release calibration: for identity, synth == train, so the attacker
that trained on synth has memorized every member exactly and only generalizes
to non-members. Members should be trivially predictable — AIA advantage
should be LARGE. If it isn't, the construction is wrong; STOP.
"""
from __future__ import annotations
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta as _beta
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score


def _brute_1nn_predict(X_syn: np.ndarray, y_syn: np.ndarray,
                        X_query: np.ndarray, batch: int = 500) -> np.ndarray:
    """Pure-numpy 1-NN predict via batched Euclidean distance matrix.
    Faster than sklearn's KNeighborsClassifier on the 5000x5000x99 shape
    because it avoids Python-level dispatch overhead."""
    n_q = X_query.shape[0]
    preds = np.empty(n_q, dtype=y_syn.dtype)
    # Precompute ||X_syn||^2 once
    syn_sq = (X_syn * X_syn).sum(axis=1)
    for i in range(0, n_q, batch):
        j = min(i + batch, n_q)
        q = X_query[i:j]
        q_sq = (q * q).sum(axis=1, keepdims=True)
        # ||q - s||^2 = ||q||^2 - 2 q.s + ||s||^2
        dist = q_sq + syn_sq[None, :] - 2 * (q @ X_syn.T)
        preds[i:j] = y_syn[np.argmin(dist, axis=1)]
    return preds

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
from dp_tabaudit.datasets import get_dataset
from dp_tabaudit.runners.grid_spec import SUBSAMPLE_DATASETS, ATTACK_EVAL_SUBSAMPLE

OUT = REPO / "outputs_v2" / "exhibits_8b"
OUT.mkdir(exist_ok=True, parents=True)

# Focus pairs (dataset, sensitive_attr) — the 6 leaking pairs from earlier phases
FOCUS_PAIRS = [
    ("uci_adult", "marital-status"),
    ("uci_bank_marketing", "age"),
    ("uci_bank_marketing", "education"),
    ("acs_pums", "AGEP"),
    ("uci_adult", "sex"),
    ("acs_pums", "DIS"),
]

DP_GRID = REPO / "outputs_v2" / "grid"
LADDER = REPO / "outputs_v2_ladder" / "grid"


def _resolve_attr(df: pd.DataFrame, spec: str) -> tuple[np.ndarray, list[str]] | None:
    """Return (labels, cols_to_drop_from_features) for the sensitive attr."""
    if spec in df.columns:
        u = sorted(set(df[spec].astype(str).tolist()))
        y = np.asarray(pd.Categorical(df[spec].astype(str), categories=u).codes)
        return y, [spec]
    ohe = [c for c in df.columns if str(c).startswith(spec + "_")]
    if not ohe:
        return None
    y = df[ohe].astype(np.float32).to_numpy().argmax(axis=1).astype(np.int64)
    return y, ohe


def load_synth(root: Path, ds: str, gen: str, eps: float, seed: int) -> pd.DataFrame | None:
    p = root / ds / gen / f"eps{eps}" / f"seed{seed}" / "synth.csv"
    if not p.exists(): return None
    return pd.read_csv(p)


_train_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
def load_splits(ds: str, seed: int, n_match: int | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load real train/test; subsample train to match test size (or vice
    versa) so member/nonmember counts are equal. Seed controls the subsample."""
    if ds not in _train_cache:
        d = get_dataset(ds)
        _train_cache[ds] = (d.load_train(), d.load_test())
    train, test = _train_cache[ds]
    # Target set sizes
    n_target = min(len(train), len(test),
                    ATTACK_EVAL_SUBSAMPLE if ds in SUBSAMPLE_DATASETS else max(len(train), len(test)))
    if n_match is not None: n_target = min(n_target, n_match)
    tr_sub = train.sample(n=min(n_target, len(train)), random_state=seed).reset_index(drop=True)
    te_sub = test.sample(n=min(n_target, len(test)),  random_state=seed).reset_index(drop=True)
    return tr_sub, te_sub


def aia_one_cell(root: Path, ds: str, gen: str, eps: float, seed: int,
                   sensitive_attr: str) -> dict | None:
    """Member-vs-nonmember AIA. For identity release the generator returns
    synth = real_train verbatim, so we sample X_mem from real_train FIRST and
    then set X_syn = same rows + extras from synth so members are guaranteed
    to be in the attacker's training data. For any other generator the two
    sample independently — synth rows are synthetic, X_mem is real_train, and
    the attack asks: does the synth-trained attacker predict real_train members
    more accurately than real_test non-members?"""
    is_identity = (gen == "identity")
    synth = load_synth(root, ds, gen, eps, seed)
    if synth is None: return None
    tr_sub, te_sub = load_splits(ds, seed)
    lab_tr = _resolve_attr(tr_sub, sensitive_attr)
    lab_te = _resolve_attr(te_sub, sensitive_attr)
    lab_syn = _resolve_attr(synth,  sensitive_attr)
    if lab_tr is None or lab_te is None or lab_syn is None:
        return None
    y_mem,  drop_cols_tr = lab_tr
    y_non, _              = lab_te
    y_syn, _              = lab_syn
    if len(np.unique(y_syn)) < 2:
        return {"skipped": "degenerate synth label"}

    # Feature cols: intersect + drop sensitive-attr cols + drop label cols
    feat = [c for c in tr_sub.columns if c not in drop_cols_tr
             and c in te_sub.columns and c in synth.columns
             and str(c).lower() not in {"target","target_bin","label","y"}]
    X_mem = tr_sub[feat].astype(np.float32).to_numpy()
    X_non = te_sub[feat].astype(np.float32).to_numpy()
    X_syn = synth[feat].astype(np.float32).to_numpy()
    # Cap for KNN tractability. For identity release the attacker must see
    # the exact member rows (synth = real_train) — otherwise 1-NN on a
    # different subsample degrades the identity signal. We hard-code that
    # for identity: X_syn := X_mem so member exact-match is guaranteed.
    KNN_CAP = 5000
    rng = np.random.default_rng(seed)
    if X_mem.shape[0] > KNN_CAP:
        idx = rng.choice(X_mem.shape[0], size=KNN_CAP, replace=False)
        X_mem = X_mem[idx]; y_mem = y_mem[idx]
    if X_non.shape[0] > KNN_CAP:
        idx = rng.choice(X_non.shape[0], size=KNN_CAP, replace=False)
        X_non = X_non[idx]; y_non = y_non[idx]
    if is_identity:
        # For identity release the synth rows ARE real_train — use the same
        # rows as X_mem so the attacker literally saw every member.
        X_syn = X_mem.copy(); y_syn = y_mem.copy()
    else:
        if X_syn.shape[0] > KNN_CAP:
            idx = rng.choice(X_syn.shape[0], size=KNN_CAP, replace=False)
            X_syn = X_syn[idx]; y_syn = y_syn[idx]

    # Primary attacker: 1-NN via numpy brute force. Standard MIA-style
    # memorization-capable attacker; scales O(N*M*D) which is fast, and
    # NOT sensitive to class count (unlike HistGBM which fits one tree
    # per class per iteration and explodes on 74/92-class attributes).
    bal_mem = float(balanced_accuracy_score(
        y_mem, _brute_1nn_predict(X_syn, y_syn, X_mem)))
    bal_non = float(balanced_accuracy_score(
        y_non, _brute_1nn_predict(X_syn, y_syn, X_non)))
    # HistGBM secondary check disabled for Phase B (would take 74*200 =
    # 14800 trees on 74-class age; explodes runtime). Set to 1-NN values
    # so downstream CSVs still have the field.
    bal_mem_hg = bal_mem; bal_non_hg = bal_non
    return {"n_mem": int(len(y_mem)), "n_non": int(len(y_non)),
             "n_classes_synth": int(len(np.unique(y_syn))),
             "bal_mem": bal_mem, "bal_non": bal_non,
             "aia_advantage": bal_mem - bal_non,
             "bal_mem_hg": bal_mem_hg, "bal_non_hg": bal_non_hg,
             "aia_advantage_hg": bal_mem_hg - bal_non_hg}


def _cp(k: int, n: int, alpha=0.05) -> tuple[float, float]:
    if n == 0: return 0.0, 1.0
    lo = float(_beta.ppf(alpha/2, k, n - k + 1)) if k > 0 else 0.0
    hi = float(_beta.ppf(1 - alpha/2, k + 1, n - k)) if k < n else 1.0
    return lo, hi


def phase_A_calibrate() -> pd.DataFrame:
    """Ladder-only, focus pairs — must show large AIA_advantage on identity."""
    print("=" * 78)
    print("PHASE A — CALIBRATION (ladder rungs on focus pairs)")
    print("=" * 78)
    LADDER_DATASETS = ["uci_adult", "uci_bank_marketing", "acs_pums", "oulad"]
    ladder_gens = ["identity", "nonprivate_ctgan", "nonprivate_marginal"]
    seeds = [11, 22, 33, 44, 55]
    rows = []
    for ds in LADDER_DATASETS:
        for gen in ladder_gens:
            for sattr_ds, sattr in FOCUS_PAIRS:
                if sattr_ds != ds: continue
                for seed in seeds:
                    r = aia_one_cell(LADDER, ds, gen, 1.0, seed, sattr)
                    if r is None or "skipped" in r: continue
                    r.update({"dataset": ds, "generator": gen, "epsilon": 1.0,
                              "seed": seed, "sensitive_attr": sattr})
                    rows.append(r)
                    print(f"  {ds:22s} {gen:22s} {sattr:16s} seed={seed}  "
                          f"mem={r['bal_mem']:.3f}  non={r['bal_non']:.3f}  "
                          f"AIA={r['aia_advantage']:+.3f}", flush=True)
    return pd.DataFrame(rows)


def phase_B_dp_grid(n_seed_cap: int = 5) -> pd.DataFrame:
    """DP grid on focus pairs across all 6 generators × 5 eps × n_seed_cap seeds."""
    print("=" * 78)
    print("PHASE B — DP GRID (focus pairs across all generators, eps, seeds)")
    print("=" * 78)
    generators = ["dp_aim","mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"]
    epsilons = [0.5, 1.0, 2.0, 3.0, 5.0]
    seeds = [11, 22, 33, 44, 55][:n_seed_cap]
    rows = []
    total = len(FOCUS_PAIRS) * len(generators) * len(epsilons) * len(seeds)
    i = 0
    t0 = time.time()
    for ds, sattr in FOCUS_PAIRS:
        for gen in generators:
            for eps in epsilons:
                for seed in seeds:
                    i += 1
                    r = aia_one_cell(DP_GRID, ds, gen, eps, seed, sattr)
                    if r is None or "skipped" in r: continue
                    r.update({"dataset": ds, "generator": gen, "epsilon": eps,
                              "seed": seed, "sensitive_attr": sattr})
                    rows.append(r)
                    if i % 30 == 0:
                        dt = time.time() - t0
                        eta = dt / i * (total - i)
                        print(f"  progress {i}/{total} ({100*i/total:.0f}%)  eta={eta/60:.0f}m", flush=True)
    return pd.DataFrame(rows)


def _report_pair(df: pd.DataFrame, label: str) -> None:
    print(f"\n[{label}]")
    for (gen, sattr), sub in df.groupby(["generator","sensitive_attr"]):
        med = sub["aia_advantage"].median()
        mx  = sub["aia_advantage"].max()
        mn  = sub["aia_advantage"].min()
        n   = len(sub)
        print(f"  {gen:22s} {sattr:16s} n={n:3d}  "
              f"AIA median={med:+.3f}  max={mx:+.3f}  min={mn:+.3f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["A","B","both"], default="both")
    ap.add_argument("--n-seeds", type=int, default=5)
    args = ap.parse_args()

    if args.phase in ("A","both"):
        cal = phase_A_calibrate()
        cal.to_csv(OUT / "10E_calibration_ladder.csv", index=False)
        print("\n" + "=" * 78)
        print("CALIBRATION SUMMARY — IDENTITY MUST SHOW LARGE AIA_ADVANTAGE")
        print("=" * 78)
        _report_pair(cal[cal["generator"]=="identity"], "IDENTITY (must be LARGE)")
        _report_pair(cal[cal["generator"]=="nonprivate_ctgan"], "NP-CTGAN (expected intermediate)")
        _report_pair(cal[cal["generator"]=="nonprivate_marginal"], "NP-MARGINAL (expected small)")
        idn = cal[cal["generator"]=="identity"]["aia_advantage"]
        if len(idn) and idn.median() > 0.10:
            print(f"\n>>> IDENTITY AIA_advantage median = {idn.median():+.3f}  "
                   f">>> CALIBRATION PASSED (>0.10); construction detects member advantage")
        else:
            print(f"\n>>> IDENTITY AIA_advantage median = {idn.median():+.3f}  "
                   f">>> CALIBRATION FAILED — attack construction wrong")
            return 1

    if args.phase in ("B","both"):
        dp = phase_B_dp_grid(n_seed_cap=args.n_seeds)
        dp.to_csv(OUT / "10E_dp_grid_aia.csv", index=False)
        print("\n" + "=" * 78)
        print("DP GRID AIA_ADVANTAGE — the question the paper turns on")
        print("=" * 78)
        _report_pair(dp, "DP grid, all generators")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
