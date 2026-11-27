# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/support/compute_eps_hat.py --project-root D:\myproject
"""Phase 7-2: compute worst-case operational ε̂ from dumped attack scores.

For each cell in a validation set, reads attack_scores_<attack>.npz for the
three membership attacks (knn_mia, centroid_mia, learning_mia), sweeps
thresholds to build the empirical ROC, and computes ε̂ at the worst-case
operating point using Clopper-Pearson confidence bounds (95% by default):

    TPR_lower = CP_lower(k_TP, n_pos, α/2)   (lower bound on TPR)
    FPR_upper = CP_upper(k_FP, n_neg, α/2)   (upper bound on FPR)
    ε̂(θ) = max( log((TPR_lower - δ) / FPR_upper),
                log((1 - FPR_upper - δ) / (1 - TPR_lower)) )
    ε̂_attack = max_θ ε̂(θ)

Then ε̂_op = max over the 3 MIA attacks (the "attacker uses the best tool").

Attribute_inference is reported on a separate axis (per-attribute advantage-
over-baseline with CP bound on the balanced-accuracy gap; NOT converted to
ε̂).

nn_sep is excluded (fidelity metric, not MIA).

Reads:  outputs_v2/grid/<ds>/<gen>/eps<e>/seed<s>/attack_scores_<atk>.npz
Writes: outputs_v2/eps_hat_validation_7-2.csv  (aggregate table)
"""
from __future__ import annotations
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta as _beta

REPO_ROOT = Path(__file__).resolve().parents[1]

DELTA_ACC = 1e-5
CI_ALPHA = 0.05  # 95% two-sided
# 7-3 lock: eps_hat_op uses only knn_mia and learning_mia (canonical MIAs
# whose labels ARE per-record membership). centroid_mia's labels are
# "nearest real neighbor in train vs test" -- a manifold-alignment signal,
# not a per-record MIA. Retained as diagnostic (manifold_align_score) but
# NOT converted to eps-hat.
MIA_ATTACKS_FOR_EPS_HAT = ("knn_mia", "learning_mia")
DIAGNOSTIC_ATTACKS = ("centroid_mia",)


def clopper_pearson_bounds(k: int, n: int, alpha: float = CI_ALPHA
                            ) -> Tuple[float, float]:
    """Exact two-sided Clopper-Pearson CI for a binomial proportion (k/n).
    Returns (lower, upper) at level 1-alpha.
    """
    if n == 0:
        return 0.0, 1.0
    if k == 0:
        lo = 0.0
    else:
        lo = _beta.ppf(alpha / 2, k, n - k + 1)
    if k == n:
        hi = 1.0
    else:
        hi = _beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def eps_hat_from_scores(scores: np.ndarray, labels: np.ndarray,
                        *, delta: float = DELTA_ACC,
                        alpha: float = CI_ALPHA,
                        ) -> Dict[str, float]:
    """Compute worst-case ε̂ with Clopper-Pearson bounds from raw scores.

    Returns dict with n_pos, n_neg, best_thr, best_TPR, best_FPR,
    eps_hat_point (from empirical TPR/FPR), and eps_hat_lower (from
    CP-adjusted TPR_lower / FPR_upper).
    """
    labels = labels.astype(np.int64)
    scores = scores.astype(np.float64)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {"n_pos": n_pos, "n_neg": n_neg, "best_thr": np.nan,
                "best_TPR": np.nan, "best_FPR": np.nan,
                "eps_hat_point": np.nan, "eps_hat_lower": np.nan}
    # Consider unique thresholds. For efficiency, sort scores and compute
    # cumulative TP / FP counts.
    order = np.argsort(-scores)   # descending: larger score first
    lab_sorted = labels[order]
    scr_sorted = scores[order]
    # After including the top k predictions:
    #   TP(k) = sum of positives in top k
    #   FP(k) = k - TP(k)
    cum_tp = np.cumsum(lab_sorted == 1)
    cum_fp = np.cumsum(lab_sorted == 0)

    best = {"eps_hat_point": -np.inf, "eps_hat_lower": -np.inf,
            "best_thr": np.nan, "best_TPR": np.nan, "best_FPR": np.nan,
            "best_TPR_lower": np.nan, "best_FPR_upper": np.nan}
    # Sweep thresholds: at each distinct score value, compute TPR/FPR.
    for k in range(1, len(lab_sorted) + 1):
        # Only evaluate at the last index for each score value (to align with
        # threshold semantics).
        if k < len(lab_sorted) and scr_sorted[k] == scr_sorted[k - 1]:
            continue
        tp = int(cum_tp[k - 1]); fp = int(cum_fp[k - 1])
        tpr = tp / n_pos
        fpr = fp / n_neg
        # Point estimate
        eps_point = -np.inf
        if fpr > 0 and tpr > delta:
            eps_point = max(eps_point, math.log((tpr - delta) / fpr))
        if tpr < 1 and (1 - fpr - delta) > 0:
            eps_point = max(eps_point, math.log((1 - fpr - delta) / (1 - tpr)))
        # CP-bounded
        tpr_lo, _ = clopper_pearson_bounds(tp, n_pos, alpha)
        _, fpr_hi = clopper_pearson_bounds(fp, n_neg, alpha)
        eps_lb = -np.inf
        if fpr_hi > 0 and tpr_lo > delta:
            eps_lb = max(eps_lb, math.log((tpr_lo - delta) / fpr_hi))
        if tpr_lo < 1 and (1 - fpr_hi - delta) > 0:
            eps_lb = max(eps_lb, math.log((1 - fpr_hi - delta) / (1 - tpr_lo)))
        if eps_lb > best["eps_hat_lower"]:
            best.update({
                "eps_hat_point": eps_point,
                "eps_hat_lower": eps_lb,
                "best_thr": float(scr_sorted[k - 1]),
                "best_TPR": tpr,
                "best_FPR": fpr,
                "best_TPR_lower": tpr_lo,
                "best_FPR_upper": fpr_hi,
            })
    if best["eps_hat_lower"] == -np.inf:
        best["eps_hat_lower"] = 0.0
    if best["eps_hat_point"] == -np.inf:
        best["eps_hat_point"] = 0.0
    return {"n_pos": n_pos, "n_neg": n_neg, **best}


def _cell_dir(dataset: str, generator: str, epsilon: float, seed: int) -> Path:
    return REPO_ROOT / "outputs_v2" / "grid" / dataset / generator\
        / f"eps{epsilon}" / f"seed{seed}"


def process_cell(dataset: str, generator: str, epsilon: float, seed: int
                 ) -> Dict[str, float]:
    cell = _cell_dir(dataset, generator, epsilon, seed)
    out = {"dataset": dataset, "generator": generator,
            "epsilon_declared": epsilon, "seed": seed}
    per_attack_eps = []
    # Canonical MIAs → eps_hat_op.
    for atk in MIA_ATTACKS_FOR_EPS_HAT:
        p = cell / f"attack_scores_{atk}.npz"
        if not p.exists():
            out[f"{atk}_eps_lower"] = np.nan
            out[f"{atk}_eps_point"] = np.nan
            continue
        d = np.load(p)
        r = eps_hat_from_scores(d["scores"], d["labels"])
        out[f"{atk}_eps_lower"] = r["eps_hat_lower"]
        out[f"{atk}_eps_point"] = r["eps_hat_point"]
        out[f"{atk}_TPR"] = r["best_TPR"]
        out[f"{atk}_FPR"] = r["best_FPR"]
        per_attack_eps.append(r["eps_hat_lower"])
    out["eps_hat_op_lower"] = float(np.nanmax(per_attack_eps)) if per_attack_eps else np.nan

    # Diagnostic: centroid_mia treated as manifold-alignment score. Computed
    # via the SAME formula but stored under a distinct name and NOT used in
    # eps_hat_op. Operating-point TPR/FPR reported so we can show degeneracy
    # (e.g. TPR=1.0/FPR=0.97 = near-constant classifier).
    for atk in DIAGNOSTIC_ATTACKS:
        p = cell / f"attack_scores_{atk}.npz"
        if not p.exists():
            out["manifold_align_score"] = np.nan
            continue
        d = np.load(p)
        r = eps_hat_from_scores(d["scores"], d["labels"])
        out["manifold_align_score"] = r["eps_hat_lower"]
        out["manifold_align_TPR"] = r["best_TPR"]
        out["manifold_align_FPR"] = r["best_FPR"]
        # Degenerate operating point flag: TPR and FPR both near 1 (or both
        # near 0) means the "attacker" is essentially the constant classifier.
        tpr = r["best_TPR"]; fpr = r["best_FPR"]
        out["manifold_align_degenerate"] = bool(
            (tpr > 0.95 and fpr > 0.95) or (tpr < 0.05 and fpr < 0.05)
        ) if (tpr is not None and fpr is not None and not (
              np.isnan(tpr) or np.isnan(fpr))) else False

    # Attribute inference — separate axis (advantage over baseline w/ CP CI).
    attr_records = []
    for p in cell.glob("attack_scores_attribute_inference__*.npz"):
        spec = p.stem.replace("attack_scores_attribute_inference__", "")
        d = np.load(p)
        y_true = d["y_test_arr"].astype(np.int64)
        y_pred = d["y_synth_pred_arr"].astype(np.int64)
        n = len(y_true)
        n_correct = int((y_true == y_pred).sum())
        acc = n_correct / n
        # Baseline: 1 / n_classes (uniform-guess); use majority-class-guess
        # as tighter alternative if requested (currently 1/n_classes for
        # simplicity + comparability with paper_definition).
        n_classes = int(d.get("n_classes", 2))
        baseline = 1.0 / max(n_classes, 1)
        adv = max(0.0, acc - baseline)
        # CP CI on accuracy -> lower CI on advantage
        acc_lo, acc_hi = clopper_pearson_bounds(n_correct, n)
        adv_lo = max(0.0, acc_lo - baseline)
        attr_records.append({"spec": spec, "n": n, "acc": acc,
                              "n_classes": n_classes, "baseline": baseline,
                              "advantage": adv, "advantage_lower": adv_lo})
    out["n_sensitive_attrs"] = len(attr_records)
    if attr_records:
        top = max(attr_records, key=lambda r: r["advantage_lower"])
        out["attr_adv_lower_max"] = top["advantage_lower"]
        out["attr_top_spec"] = top["spec"]
        out["attr_top_n_classes"] = top["n_classes"]
        out["attr_specs"] = ";".join(r["spec"] for r in attr_records)
        out["attr_advs_lower"] = ";".join(f"{r['spec']}={r['advantage_lower']:.3f}"
                                            for r in attr_records)
    else:
        out["attr_adv_lower_max"] = np.nan
        out["attr_top_spec"] = ""
        out["attr_top_n_classes"] = 0
        out["attr_specs"] = ""
        out["attr_advs_lower"] = ""
    return out


def cross_dataset_cells() -> List[Tuple[str, str, float, int]]:
    """7-3: 6 datasets × 5 gens × 2 ε × seed=11, minus the pate_gan × heart SKIP."""
    datasets = ["acs_pums", "oulad", "uci_adult", "uci_bank_marketing",
                "uci_dropout", "uci_heart_disease"]
    gens = ["dp_diffusion", "dp_ctgan", "pate_gan", "dp_privbayes", "mst"]
    eps_grid = [1.0, 5.0]
    seed = 11
    skip = {("pate_gan", "uci_heart_disease")}
    cells = []
    for ds in datasets:
        for gen in gens:
            if (gen, ds) in skip:
                continue
            for eps in eps_grid:
                cells.append((ds, gen, eps, seed))
    return cells


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs_v2/eps_hat_validation_7-3.csv")
    ap.add_argument("--set", choices=["7-2", "7-3"], default="7-3",
                     help="7-2 = oulad-only original set; 7-3 = cross-dataset")
    args = ap.parse_args()

    if args.set == "7-2":
        cells = [("oulad", gen, eps, 11)
                 for gen in ["dp_diffusion","dp_ctgan","pate_gan","dp_privbayes","mst"]
                 for eps in [1.0, 5.0]]
    else:
        cells = cross_dataset_cells()

    rows = [process_cell(*c) for c in cells]
    df = pd.DataFrame(rows)
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path}  ({len(df)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
