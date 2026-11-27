# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/phase1_steps123.py --project-root D:\myproject
"""DP-TabAudit revision - Phase 1, steps 1-3 (tie-robust re-aggregation,
degenerate-cell classification, cleaned pooled estimates).

READ-ONLY w.r.t. committed data: reads the two committed per-cell 1-NN CSVs and
writes ALL outputs to outputs_v3/phase1/. Does not touch any committed file,
the manuscript, or any generator.
"""
from __future__ import annotations
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import numpy as np, pandas as pd
from pathlib import Path

REPO = Path(_bdma_paths.path(r"D:\myproject"))
SRC  = REPO / "outputs_v2" / "exhibits_8b"
OUT  = REPO / "outputs_v3" / "phase1"
OUT.mkdir(parents=True, exist_ok=True)

NOISE_P99 = 0.0323
N_BOOT    = 10000
CI_SEED   = 20260810

# ---------------------------------------------------------------- load + merge
e = pd.read_csv(SRC / "10E_dp_grid_aia.csv").rename(columns={"n_classes_synth": "n_classes"})
a = pd.read_csv(SRC / "11TA_dp_grid_aia.csv")
cols = ["dataset","generator","epsilon","seed","sensitive_attr",
        "bal_mem","bal_non","aia_advantage","n_classes","n_mem","n_non"]
df = pd.concat([e[cols], a[cols]], ignore_index=True)
df["classes_per_row"] = df["n_classes"] / df["n_mem"].clip(lower=1)

# ---------------------------------------------------------------- estimators
def _boot_idx(n, n_boot, seed):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))

def boot_median_ci(arr, n_boot=N_BOOT, seed=CI_SEED):
    x = np.asarray(arr, float); x = x[np.isfinite(x)]
    if len(x) == 0: return (np.nan, np.nan, np.nan)
    b = np.median(x[_boot_idx(len(x), n_boot, seed)], axis=1)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def bca_mean_ci(arr, n_boot=N_BOOT, seed=CI_SEED, alpha=0.05):
    """Bias-corrected and accelerated bootstrap CI for the MEAN."""
    x = np.asarray(arr, float); x = x[np.isfinite(x)]
    n = len(x)
    if n < 2: return (float(x.mean()) if n else np.nan, np.nan, np.nan)
    theta_hat = float(x.mean())
    boots = x[_boot_idx(n, n_boot, seed)].mean(axis=1)
    # bias-correction z0
    prop = np.mean(boots < theta_hat)
    prop = min(max(prop, 1.0/(n_boot+1)), 1.0 - 1.0/(n_boot+1))  # guard 0/1
    from scipy.stats import norm
    z0 = norm.ppf(prop)
    # acceleration from jackknife
    jk = (x.sum() - x) / (n - 1)                 # leave-one-out means
    jbar = jk.mean()
    num = np.sum((jbar - jk) ** 3)
    den = 6.0 * (np.sum((jbar - jk) ** 2) ** 1.5)
    acc = num / den if den != 0 else 0.0
    zl, zu = norm.ppf(alpha/2), norm.ppf(1 - alpha/2)
    def adj(z):
        return norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
    lo_p, hi_p = adj(zl), adj(zu)
    lo = float(np.percentile(boots, 100*lo_p))
    hi = float(np.percentile(boots, 100*hi_p))
    return theta_hat, lo, hi

def hodges_lehmann(arr):
    x = np.asarray(arr, float); x = x[np.isfinite(x)]
    if len(x) == 0: return np.nan
    i, j = np.triu_indices(len(x), k=0)          # include i==j (one-sample HL)
    walsh = (x[i] + x[j]) / 2.0
    return float(np.median(walsh))

def frac_above_floor(arr, thr=NOISE_P99):
    x = np.asarray(arr, float); x = x[np.isfinite(x)]
    return float(np.mean(np.abs(x) > thr)) if len(x) else np.nan

# ---------------------------------------------------------------- classification
UNIT_TOL = 1e-6
def is_unit_fraction(b):
    """True if b ~ 1/k for an integer k>=2 (constant-predictor BalAcc signature)."""
    if not np.isfinite(b) or b <= 0: return False
    k = round(1.0 / b)
    return k >= 2 and abs(b - 1.0 / k) <= UNIT_TOL

RATIO_THR = 0.5   # classes_per_row >= 0.5  => near one-class-per-row (continuous target)

def classify_row(r):
    if r["classes_per_row"] >= RATIO_THR:
        return "degenerate_continuous_target"
    bm, bn = r["bal_mem"], r["bal_non"]
    # constant-predictor collapse (single predicted class):
    #   BalAcc = 1/K on each side (unit fraction), or 0 on each side when the
    #   collapsed class is absent from the query's true labels.
    zero_both   = (bm == 0.0) and (bn == 0.0)
    unit_both   = is_unit_fraction(bm) and is_unit_fraction(bn)
    unit_tied0  = (r["aia_advantage"] == 0.0) and (is_unit_fraction(bm) or bm == 0.0)
    if zero_both or unit_both or unit_tied0:
        return "degenerate_constant_predictor"
    return "normal"

df["cell_class"] = df.apply(classify_row, axis=1)
df["is_degenerate"] = df["cell_class"] != "normal"
df.to_csv(OUT / "cell_classification.csv", index=False)

# ---------------------------------------------------------------- STEP 1: before/after
def summarize(arr):
    med, mlo, mhi = boot_median_ci(arr)
    mean, blo, bhi = bca_mean_ci(arr)
    return dict(n=int(np.sum(np.isfinite(arr))),
                old_median=med, old_med_ci_lo=mlo, old_med_ci_hi=mhi,
                old_med_ci_width=mhi-mlo,
                mean=mean, mean_bca_lo=blo, mean_bca_hi=bhi,
                hodges_lehmann=hodges_lehmann(arr),
                frac_abs_gt_floor=frac_above_floor(arr),
                mean_ci_excl0=(blo > 0) or (bhi < 0),
                mean_exceeds_floor=abs(mean) > NOISE_P99)

rows = []
for ds, sub in df.groupby("dataset"):
    d = {"scope": ds}; d.update(summarize(sub["aia_advantage"].to_numpy())); rows.append(d)
d = {"scope": "POOLED_ALL"}; d.update(summarize(df["aia_advantage"].to_numpy())); rows.append(d)
before_after = pd.DataFrame(rows)
before_after.to_csv(OUT / "step1_before_after.csv", index=False)

# ---------------------------------------------------------------- STEP 2: counts
counts_dge = (df.groupby(["dataset","generator","epsilon","cell_class"]).size()
                .unstack(fill_value=0).reset_index())
for c in ["normal","degenerate_continuous_target","degenerate_constant_predictor"]:
    if c not in counts_dge.columns: counts_dge[c] = 0
counts_dge["n_total"] = counts_dge[["normal","degenerate_continuous_target","degenerate_constant_predictor"]].sum(axis=1)
counts_dge["degen_rate"] = ((counts_dge["degenerate_continuous_target"]
                              + counts_dge["degenerate_constant_predictor"]) / counts_dge["n_total"]).round(3)
counts_dge.to_csv(OUT / "step2_counts_by_dataset_gen_eps.csv", index=False)

counts_dg = (df.groupby(["dataset","generator","cell_class"]).size()
               .unstack(fill_value=0).reset_index())
for c in ["normal","degenerate_continuous_target","degenerate_constant_predictor"]:
    if c not in counts_dg.columns: counts_dg[c] = 0
counts_dg["n_total"] = counts_dg[["normal","degenerate_continuous_target","degenerate_constant_predictor"]].sum(axis=1)
counts_dg["degen_rate"] = ((counts_dg["degenerate_continuous_target"]
                             + counts_dg["degenerate_constant_predictor"]) / counts_dg["n_total"]).round(3)
counts_dg.to_csv(OUT / "step2_counts_by_dataset_gen.csv", index=False)

# ---------------------------------------------------------------- STEP 3: cleaned
clean = df[~df["is_degenerate"]].copy()
rows = []
for ds, sub in clean.groupby("dataset"):
    d = {"scope_type": "dataset", "scope": ds}; d.update(summarize(sub["aia_advantage"].to_numpy())); rows.append(d)
for gen, sub in clean.groupby("generator"):
    d = {"scope_type": "generator", "scope": gen}; d.update(summarize(sub["aia_advantage"].to_numpy())); rows.append(d)
for (ds, gen), sub in clean.groupby(["dataset","generator"]):
    d = {"scope_type": "dataset_x_generator", "scope": f"{ds} | {gen}"}
    d.update(summarize(sub["aia_advantage"].to_numpy())); rows.append(d)
cleaned = pd.DataFrame(rows)
cleaned.to_csv(OUT / "step3_cleaned_estimates.csv", index=False)

# ================================================================= print report
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
def f(x, p=4):
    return f"{x:+.{p}f}" if isinstance(x,(int,float,np.floating)) and np.isfinite(x) else str(x)

print("="*100)
print("STEP 1 - BEFORE/AFTER (per dataset, pooled over generators/eps/seeds/attrs)")
print("="*100)
print(f"{'scope':20s} {'n':>4s} | {'OLD median':>11s} {'old CI':>20s} {'w':>7s} || "
      f"{'mean':>9s} {'BCa CI':>22s} {'HL':>9s} {'frac|adv|>fl':>12s} {'mean excl0':>10s}")
for _, r in before_after.iterrows():
    print(f"{r['scope']:20s} {int(r['n']):>4d} | {f(r['old_median']):>11s} "
          f"[{f(r['old_med_ci_lo'])},{f(r['old_med_ci_hi'])}] {r['old_med_ci_width']:>7.4f} || "
          f"{f(r['mean'],5):>9s} [{f(r['mean_bca_lo'],5)},{f(r['mean_bca_hi'],5)}] "
          f"{f(r['hodges_lehmann'],5):>9s} {r['frac_abs_gt_floor']:>12.3f} "
          f"{str(bool(r['mean_ci_excl0'])):>10s}")

print("\n" + "="*100)
print("STEP 2 - DEGENERATE-CELL CLASSIFICATION (per dataset x generator)")
print(f"  rule: continuous-target = classes_per_row >= {RATIO_THR}; "
      f"constant-predictor = BalAcc unit-fraction/zero on both sides (inferred from committed BalAcc)")
print("="*100)
print(f"{'dataset':20s} {'generator':13s} {'normal':>7s} {'cont':>6s} {'const':>6s} {'tot':>5s} {'degen_rate':>10s}")
for _, r in counts_dg.iterrows():
    print(f"{r['dataset']:20s} {r['generator']:13s} {int(r['normal']):>7d} "
          f"{int(r['degenerate_continuous_target']):>6d} {int(r['degenerate_constant_predictor']):>6d} "
          f"{int(r['n_total']):>5d} {r['degen_rate']:>10.3f}")
tot = df["cell_class"].value_counts()
print("\n  TOTAL cells:", len(df), "| ",
      "normal=%d  continuous=%d  constant=%d" % (
          int(tot.get("normal",0)), int(tot.get("degenerate_continuous_target",0)),
          int(tot.get("degenerate_constant_predictor",0))))

print("\n" + "="*100)
print("STEP 3 - CLEANED POOLED ESTIMATES (degenerate cells EXCLUDED), mean + BCa CI")
print("="*100)
print(f"{'scope_type':20s} {'scope':28s} {'n':>4s} {'mean':>10s} {'BCa CI':>24s} {'HL':>10s} "
      f"{'excl0':>6s} {'>floor':>7s} {'frac>fl':>8s}")
for _, r in cleaned.iterrows():
    flag_excl = "YES" if r["mean_ci_excl0"] else "no"
    flag_fl   = "YES" if r["mean_exceeds_floor"] else "no"
    print(f"{r['scope_type']:20s} {r['scope']:28s} {int(r['n']):>4d} {f(r['mean'],5):>10s} "
          f"[{f(r['mean_bca_lo'],5)},{f(r['mean_bca_hi'],5)}] {f(r['hodges_lehmann'],5):>10s} "
          f"{flag_excl:>6s} {flag_fl:>7s} {r['frac_abs_gt_floor']:>8.3f}")

print("\n  NOISE_P99 floor =", NOISE_P99)
print("  wrote:", OUT)
