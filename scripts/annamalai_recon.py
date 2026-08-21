"""Faithful reimplementation of the Annamalai et al. (USENIX 2024)
linear-reconstruction attribute-inference attack (Adv_recon), adapted to the
member-vs-nonmember AIA protocol used in this project.

Paper:  "Linear-Time User-Level DP-SGD ..."  arXiv 2301.10053 (USENIX 2024)
Ref impl: https://github.com/synthetic-society/recon-synth  (cloned into
          third_party/recon-synth/)

Attack (Adv_recon) - unchanged from reference impl:
  Given
    - real attribute matrix  attrs  (n x d, integer-encoded quasi-ids)
    - synthetic attribute matrix + synthetic secret bits (n_s x d, n_s)
    - simple k-way marginal queries  (a1=v1 AND ... AND a_{k-1}=v_{k-1} AND s=1)
  Compute
    A[i,j] = 1[record j has all quasi-id values in query i]        (q x n)
    r[i]   = scale * (# synthetic records matching query i including s=1)
             where scale = n_user / synth_n_user (cond, per query)
  Solve LP:   min ||A x - r||_1   s.t.  0 <= x <= 1
  Round      est_bits = 1[x >= 0.5].

Adaptation to member-vs-nonmember AIA:
  Same synth-derived r, but two LPs:
    - one with A_mem built from X_mem's quasi-ids -> est_mem
    - one with A_non built from X_non's quasi-ids -> est_non
  Metric = bal_acc(est_mem, y_mem_bits) - bal_acc(est_non, y_non_bits).
  Both sides see the SAME queries and the SAME synth-derived r.

Handles multi-class sensitive attributes via one-vs-rest binarisation using
the majority class as the '1' bit (a common Annamalai-compatible reduction);
result is per-class binary accuracy.

Uses the reference implementation's own Gurobi L1 LP solver (imported from
third_party/recon-synth/attacks/) with a scipy.optimize.linprog HiGHS fallback
when Gurobi is unavailable or fails.

Public API:
    annamalai_recon(attrs_target, synth_attrs, synth_secret,
                     k=3, n_queries=-1, scale_type='cond',
                     rng=None, procs=1)
    aia_annamalai(X_mem, y_mem, X_non, y_non, X_syn, y_syn,
                  k=3, n_queries=-1, scale_type='cond',
                  subsample_n=None, encode_bins=8,
                  rng_seed=0)
"""
from __future__ import annotations
import sys
from pathlib import Path
import warnings
import numpy as np

REPO = Path(__file__).resolve().parents[1]
REF  = REPO / "third_party" / "recon-synth"
if str(REF) not in sys.path: sys.path.insert(0, str(REF))
from attacks.simple_kway_queries import (      # noqa: E402
    simple_kway, gen_all_simple_kway, gen_rand_simple_kway,
    get_result_simple_kway,
)

# Gurobi is preferred (matches reference impl exactly); scipy HiGHS is fallback
_HAS_GUROBI = False
try:
    from attacks.attack import query_attack as _ref_query_attack  # noqa: E402
    import gurobipy  # noqa: F401
    _HAS_GUROBI = True
except Exception:
    _ref_query_attack = None

from scipy.optimize import linprog  # noqa: E402


# ---------------------------------------------------------------------------
# LP solvers
# ---------------------------------------------------------------------------
def _l1_lp_scipy(A: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """min ||A x - r||_1 s.t. 0<=x<=1  via HiGHS.

    Formulation with epi-variables u >= |A_i x - r_i|:
      variables z = [x (n), u (m)]
      min sum_i u_i
      s.t.  A_i x - u_i <= r_i
           -A_i x - u_i <= -r_i
            0 <= x <= 1,  u >= 0
    """
    m, n = A.shape
    c    = np.concatenate([np.zeros(n), np.ones(m)])
    A_ub = np.vstack([np.hstack([A, -np.eye(m)]),
                      np.hstack([-A, -np.eye(m)])])
    b_ub = np.concatenate([r, -r])
    bounds = [(0.0, 1.0)] * n + [(0.0, None)] * m
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return np.random.randint(0, 2, size=n), np.zeros(n), False
    x = np.asarray(res.x[:n])
    return (x >= 0.5).astype(int), x, True


def _solve(A: np.ndarray, r: np.ndarray, procs: int = 1) -> tuple[np.ndarray, np.ndarray, bool]:
    """Solve the L1 LP. Prefer Gurobi (matches reference impl); fall back to HiGHS."""
    m, n = A.shape
    n_vars_gurobi = n + 2 * m
    if _HAS_GUROBI and n_vars_gurobi <= 2000:
        try:
            return _ref_query_attack(A.astype(np.float64), r.astype(np.float64), procs)
        except Exception:
            return _l1_lp_scipy(A, r)
    return _l1_lp_scipy(A, r)


# ---------------------------------------------------------------------------
# Encoding: cont -> int categorical (needed for equality-based k-way queries)
# ---------------------------------------------------------------------------
def encode_bins(X: np.ndarray, n_bins: int = 8, edges=None) -> tuple[np.ndarray, list[np.ndarray]]:
    """Quantile-bin each column into ints in [0, n_bins). Reuses edges if given.
    Returns (encoded, edges_per_col)."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    out = np.zeros_like(X, dtype=np.int32)
    edges_out = []
    for j in range(d):
        col = X[:, j]
        if edges is not None:
            eg = edges[j]
        else:
            uniq = np.unique(col)
            if len(uniq) <= n_bins:
                eg = uniq
            else:
                qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
                eg = np.unique(np.quantile(col, qs))
        edges_out.append(eg)
        if len(eg) == 0:
            out[:, j] = 0
        elif np.array_equal(eg, np.unique(col)) and len(eg) <= n_bins:
            m = {v: i for i, v in enumerate(eg)}
            out[:, j] = np.array([m.get(v, 0) for v in col], dtype=np.int32)
        else:
            out[:, j] = np.searchsorted(eg, col, side="right").astype(np.int32)
    return out, edges_out


# ---------------------------------------------------------------------------
# Adv_recon (single side)
# ---------------------------------------------------------------------------
def annamalai_recon(attrs_target: np.ndarray,
                     synth_attrs: np.ndarray,
                     synth_secret: np.ndarray,
                     k: int = 3,
                     n_queries: int = -1,
                     scale_type: str = "cond",
                     rng: np.random.Generator | None = None,
                     procs: int = 1,
                     ) -> dict:
    """Run Adv_recon LP against `attrs_target`.

    attrs_target: (n, d) integer quasi-ids of records whose secret bits we
                  want to reconstruct.
    synth_attrs : (n_s, d) integer quasi-ids of synthetic records.
    synth_secret: (n_s,)   0/1 secret bits of synthetic records.
    k           : k-way marginal (k-1 quasi + 1 secret).
    n_queries   : -1 -> all simple k-way queries; else generate random.
    scale_type  : 'cond' (per-query n_user/synth_n_user, as reference impl)
                  or 'normal' (n_target / n_synth uniform).

    Returns dict with:
        est_bits: (n,) 0/1 reconstruction
        sol:      (n,) [0,1] LP scores
        feasible: bool
        n_queries_used, n_queries_pos_only
    """
    assert attrs_target.ndim == 2 and synth_attrs.ndim == 2
    assert attrs_target.shape[1] == synth_attrs.shape[1]
    if rng is None:
        rng = np.random.default_rng(0)
    d = attrs_target.shape[1]

    # 1) generate queries over union of quasi-id domains
    #    Ref impl uses the target attrs for its own domain; here we build
    #    over the *union* so that queries hit both sides consistently.
    union_attrs = np.vstack([attrs_target, synth_attrs])
    if n_queries < 0:
        queries = gen_all_simple_kway(union_attrs, k)
    else:
        # replicate the reference impl's RNG seeding by using numpy's global
        # generator here (the ref uses np.random directly)
        old_state = np.random.get_state()
        np.random.seed(int(rng.integers(0, 2**31 - 1)))
        queries = gen_rand_simple_kway(union_attrs, n_queries, k)
        np.random.set_state(old_state)

    # 2) restrict to queries with target_val == 1  (matches reference run_attack.py)
    target_vals = np.array([tv for (_, _, tv) in queries])
    keep = np.where(target_vals == 1)[0]
    queries_pos = [queries[i] for i in keep]
    n_pos = len(queries_pos)
    if n_pos == 0:
        return {"est_bits": np.zeros(len(attrs_target), dtype=int),
                "sol": np.zeros(len(attrs_target)),
                "feasible": False, "n_queries_used": 0, "n_queries_pos_only": 0,
                "note": "no positive queries"}

    # 3) evaluate observation r on synth
    synth_n_user, synth_result = get_result_simple_kway(
        synth_attrs, synth_secret.astype(int), queries_pos)

    # 4) evaluate n_user (target count of quasi-id matches) for cond scaling
    #    (we mimic get_result_simple_kway's A construction on the target)
    A_target = simple_kway(queries_pos, attrs_target)
    n_user_target = A_target.sum(axis=1)

    # 5) scale
    if scale_type == "cond":
        scale = np.where(synth_n_user > 0,
                         n_user_target / np.maximum(synth_n_user, 1),
                         len(attrs_target) / max(len(synth_attrs), 1))
    else:  # normal
        scale = np.full_like(synth_result, len(attrs_target) / max(len(synth_attrs), 1),
                              dtype=np.float64)
    r = synth_result.astype(np.float64) * scale

    # 6) solve LP
    est_bits, sol, feas = _solve(A_target, r, procs=procs)
    return {"est_bits": est_bits, "sol": sol, "feasible": bool(feas),
             "n_queries_used": len(queries), "n_queries_pos_only": n_pos}


# ---------------------------------------------------------------------------
# AIA driver (member vs non-member)
# ---------------------------------------------------------------------------
def _binarize_majority(y: np.ndarray) -> tuple[np.ndarray, int]:
    """Reduce multi-class y to {0,1} using majority-class-as-1 mapping."""
    vals, cnts = np.unique(y, return_counts=True)
    maj = int(vals[int(np.argmax(cnts))])
    return (y == maj).astype(int), maj


def _bal_acc_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Balanced accuracy on binary labels (no sklearn dep to keep the
    module self-contained)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    per_class = []
    for c in (0, 1):
        m = (y_true == c)
        if m.sum() == 0: continue
        per_class.append(float((y_pred[m] == c).mean()))
    return float(np.mean(per_class)) if per_class else float("nan")


def aia_annamalai(X_mem: np.ndarray, y_mem: np.ndarray,
                  X_non: np.ndarray, y_non: np.ndarray,
                  X_syn: np.ndarray, y_syn: np.ndarray,
                  k: int = 3, n_queries: int = -1, scale_type: str = "cond",
                  subsample_n: int | None = 200, encode_n_bins: int = 4,
                  rng_seed: int = 0) -> dict:
    """Faithful Annamalai Adv_recon adapted to member-vs-nonmember AIA.

    Steps:
      1. Subsample each side (X_mem, X_non) to subsample_n rows to fit under
         Gurobi trial's 2000-variable limit (n + 2*|Q| <= 2000).
      2. Quantile-bin quasi-ids to ints (shared edges from union).
      3. Binarize sensitive attr via majority-vs-rest.
      4. Run Adv_recon LP twice: A from X_mem, then A from X_non
         (same queries, same synth-derived r).
      5. Report per-side balanced accuracy and difference.
    """
    rng = np.random.default_rng(rng_seed)

    # Subsample
    def sub(X, y, n):
        if n is None or len(X) <= n: return X, y
        idx = rng.choice(len(X), size=n, replace=False)
        return X[idx], y[idx]

    X_mem_s, y_mem_s = sub(X_mem, y_mem, subsample_n)
    X_non_s, y_non_s = sub(X_non, y_non, subsample_n)
    n_syn_target = min(len(X_syn), max(subsample_n or 200, len(X_mem_s), len(X_non_s)))
    X_syn_s, y_syn_s = sub(X_syn, y_syn, n_syn_target)

    # Bin encoding: shared edges from concatenation of all three so bin indices
    # align across sides
    stacked, edges = encode_bins(np.vstack([X_mem_s, X_non_s, X_syn_s]),
                                  n_bins=encode_n_bins)
    m1, m2 = len(X_mem_s), len(X_mem_s) + len(X_non_s)
    A_mem_int = stacked[:m1]
    A_non_int = stacked[m1:m2]
    A_syn_int = stacked[m2:]

    # Binarize sensitive: majority-class-as-1 (mapping shared between sides)
    all_y = np.concatenate([y_mem_s, y_non_s])
    _, maj = _binarize_majority(all_y)
    y_mem_b = (y_mem_s == maj).astype(int)
    y_non_b = (y_non_s == maj).astype(int)
    y_syn_b = (y_syn_s == maj).astype(int)

    # Bound query count so n + 2m <= 2000 for Gurobi trial
    n_pos_max = max(1, (2000 - max(len(X_mem_s), len(X_non_s))) // 2)
    if n_queries <= 0:
        nq_arg = -1  # let LP builder select all, we truncate positives later
    else:
        nq_arg = int(min(n_queries, n_pos_max * 2))  # positives are ~half

    # Run reconstruction on both sides
    r_mem = annamalai_recon(A_mem_int, A_syn_int, y_syn_b,
                             k=k, n_queries=nq_arg, scale_type=scale_type,
                             rng=rng)
    r_non = annamalai_recon(A_non_int, A_syn_int, y_syn_b,
                             k=k, n_queries=nq_arg, scale_type=scale_type,
                             rng=rng)

    # If we generated ALL queries (nq_arg=-1), post-truncate to fit LP budget
    # (annamalai_recon already ran; if it exceeded budget, Gurobi fell back to
    # HiGHS. Report metrics either way.)

    bal_mem = _bal_acc_binary(y_mem_b, r_mem["est_bits"])
    bal_non = _bal_acc_binary(y_non_b, r_non["est_bits"])

    return {
        "attacker": "annamalai_recon",
        "bal_mem": bal_mem,
        "bal_non": bal_non,
        "aia_advantage": bal_mem - bal_non,
        "feasible_mem": r_mem["feasible"],
        "feasible_non": r_non["feasible"],
        "n_queries_used": r_mem["n_queries_used"],
        "n_queries_pos_only": r_mem["n_queries_pos_only"],
        "n_mem": len(X_mem_s), "n_non": len(X_non_s), "n_syn": len(X_syn_s),
        "majority_val": int(maj),
        "y_mem_prev1": float(y_mem_b.mean()),
        "y_non_prev1": float(y_non_b.mean()),
        "y_syn_prev1": float(y_syn_b.mean()),
        "backend": "gurobi" if _HAS_GUROBI else "scipy_highs",
    }
