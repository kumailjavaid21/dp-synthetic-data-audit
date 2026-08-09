"""Quick-look dashboard over outputs_v2/long_format_results.csv.

Prints completion + per-(generator,dataset) attack summary (mean ± 95% CI
across seeds), and saves a multi-panel figure:
  Panel 1: Centroid-MIA advantage vs eps
  Panel 2: Learning-MIA advantage vs eps
  Panel 3: KNN-MIA advantage vs eps
  Panel 4: NN-sep k5 median (log10) vs eps   [from extra_json]
Centroid points with auc_flipped=True are ringed.

Usage:
    python -m dp_tabaudit.aggregate.dashboard
"""
from __future__ import annotations
import datetime as _dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
LONG_CSV = REPO_ROOT / "outputs_v2" / "long_format_results.csv"
STATE_CSV = REPO_ROOT / "outputs_v2" / "grid_state.csv"

GEN_COLORS = {
    "dp_diffusion": "#1f77b4",
    "dp_ctgan": "#ff7f0e",
    "pate_gan": "#2ca02c",
    "dp_privbayes": "#d62728",
}


def _ci95(vals: np.ndarray):
    vals = vals[~np.isnan(vals)]
    n = len(vals)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    m = float(np.mean(vals))
    if n == 1:
        return (m, m, m)
    se = float(np.std(vals, ddof=1) / math.sqrt(n))
    return (m, m - 1.96 * se, m + 1.96 * se)


def _extra_nnsep(extra_json: str):
    try:
        e = json.loads(extra_json)
        return e.get("nnsep_k5mean_log10")
    except Exception:
        return None


def _extra_flipped(extra_json: str) -> bool:
    try:
        return bool(json.loads(extra_json).get("auc_flipped", False))
    except Exception:
        return False


def main():
    if not LONG_CSV.exists():
        print(f"[dashboard] {LONG_CSV} not found — nothing to plot yet.")
        return
    df = pd.read_csv(LONG_CSV)
    n_cells = df.groupby(["dataset", "generator", "epsilon", "seed"]).ngroups
    print(f"[dashboard] long rows={len(df)}  distinct cells={n_cells}")

    if STATE_CSV.exists():
        st = pd.read_csv(STATE_CSV)
        vc = st["status"].value_counts().to_dict()
        print(f"[dashboard] grid_state: {vc}")

    # Console summary: per (generator,dataset,attack) mean±CI across seeds&eps.
    print("\n[dashboard] attack advantage summary (mean across seeds, all eps):")
    for (g, d, a), grp in df.groupby(["generator", "dataset", "attack_name"]):
        adv = pd.to_numeric(grp["advantage"], errors="coerce").to_numpy()
        m, lo, hi = _ci95(adv)
        if not np.isnan(m):
            print(f"  {g:13s} {d:18s} {a:20s} adv={m:.4f} [{lo:.4f},{hi:.4f}] n={len(adv)}")

    datasets = sorted(df["dataset"].unique())
    generators = [g for g in GEN_COLORS if g in df["generator"].unique()]

    panels = [
        ("centroid_mia", "advantage", "Centroid-MIA advantage"),
        ("learning_mia", "advantage", "Learning-MIA advantage"),
        ("knn_mia", "advantage", "KNN-MIA advantage"),
        ("nn_sep", "nnsep", "NN-sep k5 median (log10)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes = axes.ravel()
    for ax, (atk, kind, title) in zip(axes, panels):
        sub = df[df["attack_name"] == atk].copy()
        if kind == "nnsep":
            sub["yval"] = sub["extra_json"].map(_extra_nnsep)
        else:
            sub["yval"] = pd.to_numeric(sub["advantage"], errors="coerce")
        for g in generators:
            gsub = sub[sub["generator"] == g]
            if gsub.empty:
                continue
            agg = (gsub.groupby("epsilon")["yval"]
                   .mean().reset_index().sort_values("epsilon"))
            ax.plot(agg["epsilon"], agg["yval"], marker="o", ms=5,
                    color=GEN_COLORS[g], label=g, linewidth=1.6, alpha=0.9)
            if atk == "centroid_mia":
                fl = gsub[gsub["extra_json"].map(_extra_flipped)]
                if not fl.empty:
                    fa = (fl.groupby("epsilon")["yval"].mean().reset_index())
                    ax.scatter(fa["epsilon"], fa["yval"], s=160,
                               facecolors="none", edgecolors="red",
                               linewidths=1.8, zorder=5,
                               label=f"{g} auc_flipped")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("epsilon", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
    fig.suptitle(
        f"DP-TabAudit grid dashboard — {n_cells} cells "
        f"({_dt.datetime.now().isoformat(timespec='seconds')})",
        fontsize=15, fontweight="bold", y=1.0,
    )
    fig.tight_layout()
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_png = REPO_ROOT / "outputs_v2" / f"dashboard_{ts}.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[dashboard] wrote {out_png}")


if __name__ == "__main__":
    main()
