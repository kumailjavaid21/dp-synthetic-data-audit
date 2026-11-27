#!/usr/bin/env python3
"""DP-TabAudit (BDMA) -- all data figures in one MATLAB-style script.

* Figures that existed in the TIFS version are ported 1:1 from redraw_figures.m
  (same hard-coded, previously verified numbers).
* New figures (scale law, runtime, multi-split, detection floor) read the
  Phase 9-10 source CSVs exported by the BDMA figure pack, unchanged.
* BDMA rules: Times New Roman (Liberation Serif metric clone), 9-10 pt text,
  widths 8 cm (single column) / 16 cm (double column), white background,
  heavier axis lines, thousands separated by commas.
* Palette: MATLAB colours #0072BD, #D95319, #7E2F8E plus a deeper green and the
  MATLAB dark red for thresholds; validated for colour-vision deficiency
  (all pairs pass), and every series also has its own marker shape.

Usage: python3 make_figures.py <source_data_dir> <out_dir>
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

CM = 1 / 2.54
W1, W2 = 8.0 * CM, 16.0 * CM

BLUE, ORANGE, GREEN, PURPLE = "#0072BD", "#D95319", "#2E8B57", "#7E2F8E"
RED, GRAY, DARK = "#A2142F", "#808080", "#404040"
GRID = "#DEDEDE"     # MATLAB grid ([.15 .15 .15], alpha .15) pre-blended: EPS has no alpha
BAND = "#F0F0F0"

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.linewidth": 1.0, "axes.edgecolor": "black",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.major.width": 0.9, "ytick.major.width": 0.9,
    "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.55, "grid.linestyle": "-",
    "axes.axisbelow": True,
    "lines.linewidth": 1.4, "lines.markersize": 4.5,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "#262626",
    "legend.framealpha": 1.0, "legend.borderpad": 0.35, "legend.handlelength": 1.9,
    "legend.labelspacing": 0.28, "legend.borderaxespad": 0.4,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "figure.dpi": 100,
    "axes.titlepad": 4.5, "axes.unicode_minus": True,
})


def save(fig, name):
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), facecolor="white",
                    bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, f"{name}.tiff"), dpi=600, facecolor="white",
                bbox_inches="tight", pad_inches=0.02,
                pil_kwargs={"compression": "tiff_lzw"})
    # force RGB (no alpha channel) for the TIFF
    from PIL import Image
    p = os.path.join(OUT, f"{name}.tiff")
    Image.open(p).convert("RGB").save(p, compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)


def zero_line(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(0, color=DARK, lw=0.6, zorder=1)


def pow10(x, _pos=None):
    e = int(round(np.log10(x)))
    return rf"$10^{{{e}}}$"


def comma(x, _pos=None):
    return f"{x:,.0f}"


def log_axis(ax, axis, lo_exp, hi_exp):
    ticks = [10.0 ** e for e in range(lo_exp, hi_exp + 1)]
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(pow10))
    minors = [m * 10.0 ** e for e in range(lo_exp - 1, hi_exp + 1) for m in range(2, 10)]
    a.set_minor_locator(FixedLocator(minors))
    a.set_minor_formatter(NullFormatter())


# =====================================================================
# Fig. 2  The measurement pitfall (ported from redraw_figures.m)
# =====================================================================
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.55), constrained_layout=True,
                        gridspec_kw={"width_ratios": [1.25, 0.9, 1.0]})
ds = ["acs", "adult", "bank", "oulad", "dropout", "heart*"]
stdM = np.array([0.0761, 0.0005, 0.0056, 0.0025, 0.0082, -0.0209])
stdL = np.array([0.067, -0.0006, 0.0040, 0.0012, 0.0047, -0.0298])
stdH = np.array([0.085, 0.0014, 0.0072, 0.0038, 0.0117, -0.0124])
corM = np.array([0.0021, 0.0009, -0.00004, 0.0001, 0.0035, 0.0026])
corL = np.array([0.0009, -0.0004, -0.0010, -0.0009, 0.0011, -0.0038])
corH = np.array([0.0033, 0.0024, 0.0009, 0.0011, 0.0059, 0.0089])
ax = axs[0]; x = np.arange(len(ds)); w = 0.38
ax.bar(x - w / 2, stdM, w, color=PURPLE, label="Standard", zorder=2)
ax.bar(x + w / 2, corM, w, color=BLUE, label="Corrected", zorder=2)
ax.errorbar(x - w / 2, stdM, yerr=[stdM - stdL, stdH - stdM], fmt="none", ecolor="k", elinewidth=0.7, capsize=2, zorder=3)
ax.errorbar(x + w / 2, corM, yerr=[corM - corL, corH - corM], fmt="none", ecolor="k", elinewidth=0.7, capsize=2, zorder=3)
zero_line(ax)
ax.set_xticks(x, ds, rotation=30); ax.set_xlim(-0.6, len(ds) - 0.4)
ax.set_ylabel("Measured advantage"); ax.set_ylim(-0.035, 0.10)
ax.set_title("(a) Standard vs corrected")
ax.legend(loc="upper right", fontsize=7.5)

ax = axs[1]
Y = np.array([[0.38, 0.07], [-0.41, -0.006]])
x = np.arange(2)
ax.bar(x - w / 2, Y[:, 0], w, color=PURPLE, label="Standard", zorder=2)
ax.bar(x + w / 2, Y[:, 1], w, color=BLUE, label="Corrected", zorder=2)
zero_line(ax); ax.set_xticks(x, ["TSTR\nAUC", "Marginal\nerror"])
ax.set_xlim(-0.6, 1.6); ax.set_ylim(-0.55, 0.55)
ax.set_ylabel("Correlation with utility")
ax.set_title("(b) Standard = utility")
ax.legend(loc="lower left", fontsize=7.5)
ax.text(0.97, 0.95, "heart excluded", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=DARK)

ax = axs[2]
eps = np.array([0.5, 1, 2, 3, 5])
sE = [0.0058, 0.0067, 0.0115, 0.0140, 0.0116]
cE = [0.0008, 0.0028, 0.0025, 0.0007, 0.0017]
ax.plot(eps, sE, "-o", color=PURPLE, mfc=PURPLE, label="Standard")
ax.plot(eps, cE, "-s", color=BLUE, mfc=BLUE, label="Corrected")
ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator(eps))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
ax.xaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_minor_locator(FixedLocator([]))
ax.set_xlabel(r"Privacy budget $\varepsilon$"); ax.set_ylabel("Measured advantage")
ax.set_ylim(0, 0.016); ax.set_yticks([0, 0.004, 0.008, 0.012, 0.016])
ax.set_title("(c) Persists at strong privacy")
ax.legend(loc="upper left", fontsize=7.5)
save(fig, "fig_pitfall")

# =====================================================================
# Fig. 3  Identity-release calibration of both instruments
# =====================================================================
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.75), constrained_layout=True)
memLab = ["bank: education", "bank: age", "acs: AGEP", "adult: marital-status", "acs: DIS", "adult: sex"]
memVal = [0.76, 0.68, 0.66, 0.58, 0.35, 0.31]
ax = axs[0]; y = np.arange(len(memVal))
ax.barh(y, memVal, 0.5, color=BLUE, zorder=2)
ax.set_yticks(y, memLab); ax.invert_yaxis(); ax.set_xlim(0, 0.85)
ax.set_xlabel("Identity-release advantage")
ax.set_title("(a) Memorization detector (1-NN)")
attrLab = ["dropout: Nacionality", "oulad: imd_band", "dropout: Course", "adult: sex", "heart: cp",
           "dropout: Gender", "acs: DIS", "adult: marital-status", "heart: sex", "heart: thal",
           "bank: education", "oulad: disability"]
attrVal = [0.192, 0.070, 0.062, 0.049, 0.049, 0.047, 0.042, 0.039, 0.038, 0.025, 0.024, 0.0005]
ax = axs[1]; y = np.arange(len(attrVal))
cols = [ORANGE] * 11 + [GRAY]
ax.barh(y, attrVal, 0.68, color=cols, zorder=2)
ax.set_yticks(y, attrLab); ax.invert_yaxis(); ax.set_xlim(0, 0.21)
ax.set_xlabel("Identity-release advantage")
ax.set_title("(b) Attribute-only detector (QI)")
ax.text(0.004, 11, "uninformative target", va="center", fontsize=7.5, color=DARK)
save(fig, "fig_calibration")

# =====================================================================
# Fig. 4  Instrument complementarity (adult, marital-status)
# =====================================================================
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5), constrained_layout=True)
frac = np.array([0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]) * 100
qiP = [-0.0014, -0.0001, 0.0005, 0.0011, 0.0046, 0.0063, 0.0090]
nnP = [0.0037, 0.0041, 0.0042, 0.0048, 0.0023, 0.0004, -0.0008]
qiN = [-0.0014, -0.0001, 0.0005, 0.0011, 0.0046, 0.0062, 0.0084]
nnN = [0.0037, 0.0176, 0.0205, 0.0280, 0.0463, 0.0883, 0.1608]
for ax, qi, nn, ttl in [(axs[0], qiP, nnP, "(a) Partial-record (attribute-only) spike"),
                        (axs[1], qiN, nnN, "(b) Near-duplicate spike")]:
    ax.plot(frac, qi, "-o", color=ORANGE, mfc=ORANGE, label="Attribute-only (QI)")
    ax.plot(frac, nn, "-s", color=BLUE, mfc=BLUE, label="Memorization (1-NN)")
    zero_line(ax); ax.set_xlabel("Injected spike (%)"); ax.set_ylabel("Member-vs-non-member advantage")
    ax.set_title(ttl); ax.legend(loc="upper left"); ax.set_xlim(-0.6, 20.6)
axs[0].set_ylim(-0.004, 0.012)
save(fig, "fig_spike_complementarity")

# =====================================================================
# Fig. 5  Exact calibration: scale law and runtime   (NEW, Phase 9 CSVs)
# =====================================================================
sc = pd.read_csv(os.path.join(SRC, "scale.csv"))
rt = pd.read_csv(os.path.join(SRC, "runtime_figure.csv"))
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.95), constrained_layout=True)
ax = axs[0]
spec = [("memorization/AGEP", "convolution_median_three_seeds", BLUE, "o", "Memorization, ACS AGEP"),
        ("attribute/DIS", "convolution_median_three_seeds", ORANGE, "s", "Attribute-only, ACS DIS"),
        ("resampled Nacionality profile", "exact_convolution", PURPLE, "D", "Rare-class profile")]
for ser, meth, c, m, lab in spec:
    g = sc[(sc.series == ser) & (sc.method == meth)].sort_values("n")
    ax.plot(g.n, g.centered_tau05, "-", marker=m, color=c, mfc=c, ms=4.2, label=lab, zorder=3)
    ax.plot(g.n, g.closed_form_centered_tau05, "--", color="k", lw=0.8, zorder=4)
    mc = sc[(sc.series == ser) & sc.method.isin(["B2000_MC_median_three_seeds", "hypergeometric_MC"])]
    ax.plot(mc.n, mc.centered_tau05, "x", color="k", ms=5.5, mew=0.9, zorder=5)
nn = np.array([1e3, 1e6]); ax.plot(nn, 1.1e-3 * (nn / 1e3) ** -0.5, ":", color=GRAY, lw=1.1, zorder=2)
ax.text(2.2e5, 1.1e-3 * (2.2e5 / 1e3) ** -0.5 * 1.45, r"slope $-1/2$", fontsize=8, color=DARK, rotation=-17)
ax.set_xscale("log"); ax.set_yscale("log"); log_axis(ax, "x", 3, 6); log_axis(ax, "y", -5, 0)
ax.set_xlim(7e2, 1.5e6); ax.set_ylim(6e-6, 1.0)
ax.set_xlabel("Evaluation records per side, $n$")
ax.set_ylabel(r"Centered threshold $\tau_{.05}$")
ax.set_title(r"(a) Thresholds shrink as $n^{-1/2}$")
h, l = ax.get_legend_handles_labels()
h += [Line2D([], [], ls="--", color="k", lw=0.8), Line2D([], [], ls="", marker="x", color="k", ms=5.5, mew=0.9)]
l += ["Closed form", "Monte Carlo check"]
ax.legend(h, l, loc="upper right", fontsize=7.4)

ax = axs[1]
mspec = [("naive_record_permutation", PURPLE, "Record-level permutation"),
         ("hypergeometric_MC", GREEN, "Stratified hypergeometric MC"),
         ("exact_convolution", BLUE, "Exact convolution (ours)")]
pspec = [("acs_binary", "-", "o"), ("dropout_rare", "--", "s")]
for meth, c, lab in mspec:
    for prof, ls, m in pspec:
        g = rt[(rt.method == meth) & (rt.profile == prof)].sort_values("n_per_side")
        ax.plot(g.n_per_side, g.seconds, ls, marker=m, color=c, mfc=c if ls == "-" else "white",
                mec=c, ms=4.2, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log"); log_axis(ax, "x", 3, 6); log_axis(ax, "y", -4, 3)
ax.set_xlim(7e2, 1.5e6); ax.set_ylim(2.5e-4, 3e3)
ax.set_xlabel("Evaluation records per side, $n$"); ax.set_ylabel("Calibration time (s)")
ax.set_title("(b) Exact calibration is fast")
g = rt[rt.profile == "acs_binary"].pivot_table(index="n_per_side", columns="method", values="seconds")
sp = g.loc[1e6, "naive_record_permutation"] / g.loc[1e6, "exact_convolution"]
ax.annotate("", xy=(1.0e6, g.loc[1e6, "exact_convolution"] * 1.25), xytext=(1.0e6, g.loc[1e6, "naive_record_permutation"] / 1.25),
            arrowprops=dict(arrowstyle="<->", color=DARK, lw=0.8))
ax.text(7.0e5, 4.0, f"{sp:,.0f}" + r"$\times$", ha="right", va="center", fontsize=8.5, color="k")
h = [Line2D([], [], color=c, lw=1.4) for _, c, _ in mspec] + \
    [Line2D([], [], color=DARK, ls="-", marker="o", mfc=DARK, ms=4), Line2D([], [], color=DARK, ls="--", marker="s", mfc="white", ms=4)]
l = [lab for _, _, lab in mspec] + ["ACS binary profile", "Rare-class profile"]
ax.legend(h, l, loc="upper left", fontsize=7.4)
save(fig, "fig_scale_runtime")

# =====================================================================
# Fig. 6  Multi-split inference (NEW, Phase 8 CSVs)
# =====================================================================
fp = pd.read_csv(os.path.join(SRC, "fpr.csv"))
sh = pd.read_csv(os.path.join(SRC, "shift.csv"))
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.95), constrained_layout=True,
                        gridspec_kw={"width_ratios": [1.15, 1.0]})
ax = axs[0]
designs = [("independent", "Independent"), ("overlapping", "Overlapping"),
           ("shared885", "Shared\n($n$ = 885)"), ("shared90", "Shared\n($n$ = 90)")]
meths = [("independent_seed_mean", PURPLE, "o", "Seeds as independent"),
         ("Bonferroni", GREEN, "D", "Bonferroni"),
         ("AM2", BLUE, "s", "AM2 (ours, primary)")]
a05 = fp[fp.alpha == 0.05]
for j, (meth, c, m, lab) in enumerate(meths):
    xs, med, lo, hi = [], [], [], []
    for i, (d, _) in enumerate(designs):
        r = a05[(a05.design == d) & (a05.method == meth)].rejection_rate
        xs.append(i + (j - 1) * 0.24); med.append(r.median()); lo.append(r.min()); hi.append(r.max())
    med, lo, hi = map(np.array, (med, lo, hi))
    ax.errorbar(xs, med, yerr=[med - lo, hi - med], fmt=m, color=c, mfc=c, mec=c, ms=4.8,
                elinewidth=1.1, capsize=2.5, label=lab, zorder=3)
ax.axhline(0.05, ls="--", color=RED, lw=1.0, zorder=2)
ax.set_xticks(range(4), [d[1] for d in designs]); ax.set_xlim(-0.5, 3.5)
ax.set_ylim(-0.006, 0.20); ax.set_ylabel(r"False-rejection rate at $\alpha$ = .05")
ax.set_xlabel("Evaluation-record sharing across seeds")
ax.set_title("(a) Null rejection rate (median, min–max)")
h, l = ax.get_legend_handles_labels()
h.append(Line2D([], [], ls="--", color=RED, lw=1.0)); l.append(r"Nominal $\alpha$ = .05")
ax.legend(h, l, loc="upper left", fontsize=7.6)

ax = axs[1]
ax.fill_between([3e-4, 0.05], 0.05, 1.3, color=BAND, lw=0, zorder=0)
ax.plot([3e-4, 1.3], [3e-4, 1.3], "--", color=GRAY, lw=0.9, zorder=1)
ax.axvline(0.05, ls=":", color=DARK, lw=0.8); ax.axhline(0.05, ls=":", color=DARK, lw=0.8)
for fam, c, m, lab in [("memorization", BLUE, "o", "Memorization (82)"), ("attribute", ORANGE, "s", "Attribute-only (49)")]:
    g = sh[sh.family == fam]
    ax.plot(g.old_T3_p, g.p_AM2, m, color=c, mfc=c, mec="white", mew=0.4, ms=5, ls="", label=lab, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log"); log_axis(ax, "x", -3, 0); log_axis(ax, "y", -3, 0)
ax.set_xlim(3e-4, 1.3); ax.set_ylim(3e-4, 1.3)
n_old = int((sh.old_T3_p <= 0.05).sum()); n_new = int((sh.p_AM2 <= 0.05).sum())
ax.text(4.2e-4, 0.03, f"$p\\leq$ .05: {n_old} configurations if seeds\ntreated as independent; {n_new} under AM2",
        fontsize=7.6, va="top", color="k")
ax.set_xlabel(r"Configuration $p$, seeds treated as independent")
ax.set_ylabel(r"Configuration $p$, AM2")
ax.set_title("(b) Grid configurations re-tested")
ax.legend(loc="lower right", fontsize=7.6)
save(fig, "fig_multisplit")

# =====================================================================
# Fig. 7  Memorization axis: bounded null (ported)
# =====================================================================
fig, ax = plt.subplots(figsize=(W1, 2.75), constrained_layout=True)
ds2 = ["acs", "adult", "bank", "oulad", "dropout", "heart"]
cor = np.array([0.00205, 0.00093, -0.00004, 0.00007, 0.00348, 0.00261])
clo = np.array([0.00088, -0.00030, -0.00104, -0.00096, 0.00119, -0.00392])
chi = np.array([0.00324, 0.00254, 0.00091, 0.00105, 0.00619, 0.00899])
tau = np.array([0.0144, 0.0153, 0.0125, 0.0125, 0.0498, 0.1149])
y = np.arange(len(ds2))
ax.errorbar(cor, y, xerr=[cor - clo, chi - cor], fmt="o", color=BLUE, mfc=BLUE, ms=5, elinewidth=1.1,
            capsize=2.5, label="Corrected advantage (95% BCa)", zorder=3)
ax.plot(tau, y, "^", color=RED, mfc=RED, ms=6.2, ls="", label=r"Independent $\tau_{.05}$", zorder=3)
zero_line(ax, horizontal=False)
ax.set_yticks(y, ds2); ax.invert_yaxis(); ax.set_ylim(5.6, -0.6); ax.set_xlim(-0.01, 0.13)
ax.set_xlabel("Member-vs-non-member advantage")
ax.legend(loc="lower right", fontsize=7.8)
save(fig, "fig_bounded_null")

# =====================================================================
# Fig. 8  epsilon-slope diagnostic (ported)
# =====================================================================
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), constrained_layout=True)
ax = axs[0]
obs = np.array([0.0002, 0.0012, -0.0008, 0.0011, 0.0013, -0.0017])
mds = np.array([0.0055, 0.0062, 0.0046, 0.0043, 0.0122, 0.0364])
x = np.arange(6)
ax.errorbar(x, obs, yerr=mds, fmt="o", color=BLUE, mfc=BLUE, ms=5, elinewidth=1.1, capsize=3, zorder=3)
zero_line(ax); ax.set_xticks(x, ds2, rotation=30); ax.set_xlim(-0.6, 5.6)
ax.set_ylabel(r"$\varepsilon$-slope of the advantage")
ax.set_title(r"(a) Real slope within $\pm$MDS")
ax.text(0.03, 0.05, r"whiskers: $\pm$ minimum detectable slope", transform=ax.transAxes, fontsize=7.6, color=DARK)
ax = axs[1]
mf = np.array([0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.20]) * 100
ax.plot(mf, [0.0023, 0.0057, 0.0127, 0.0221, 0.0327, 0.0484, 0.0686], "-^", color=PURPLE, mfc=PURPLE, label="bank: education")
ax.plot(mf, [0.0060, 0.0074, 0.0099, 0.0143, 0.0176, 0.0252, 0.0311], "-s", color=ORANGE, mfc=ORANGE, label="acs: DIS")
ax.plot(mf, [0.0013, 0.0034, 0.0067, 0.0096, 0.0142, 0.0225, 0.0284], "-o", color=BLUE, mfc=BLUE, label="adult: sex")
ax.axhline(0.005, ls="--", color=GRAY, lw=0.9)
ax.text(19.5, 0.0027, "MDS band", fontsize=7.6, color=DARK, ha="right", va="center")
ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator(mf))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
ax.xaxis.set_minor_locator(FixedLocator([])); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Injected memorization (%)"); ax.set_ylabel(r"Recovered $\varepsilon$-slope")
ax.set_title("(b) Positive control"); ax.legend(loc="upper left")
save(fig, "fig_eps_slope")

# =====================================================================
# Fig. 9  Membership axis sensitivity (ported)
# =====================================================================
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), constrained_layout=True)
ax = axs[0]
fr = np.array([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]) * 100
for vals, c, m, lab in [([-0.0007, -0.0007, -0.0007, 0.041, 0.367, 0.691, 1.579, 1.489, 2.264, 3.029, 5.869], BLUE, "o", "acs"),
                        ([-0.0007, -0.0007, -0.0007, -0.0005, 0.725, 1.835, 2.738, 3.575, 4.137, 5.133, 6.006], ORANGE, "s", "adult"),
                        ([-0.0007, -0.0007, -0.0007, -0.0006, 0.614, 1.454, 2.564, 3.466, 4.201, 4.963, 6.006], GREEN, "^", "bank"),
                        ([-0.0006, -0.0006, -0.0007, -0.0006, 0.020, 0.587, 1.419, 1.640, 1.784, 2.294, 5.870], PURPLE, "D", "oulad")]:
    ax.plot(fr, vals, "-", marker=m, color=c, mfc=c, ms=3.8, label=lab, zorder=3)
ax.axvline(1, ls="--", color=RED, lw=0.9); ax.text(0.9, 4.6, r"$\approx$1% floor", color=RED, fontsize=7.6, ha="right")
ax.axhline(6.0, ls=":", color=GRAY, lw=0.9); ax.text(0.06, 6.08, "statistical cap", fontsize=7.6, color=DARK)
ax.axhline(3.1, ls="-.", color=GRAY, lw=0.9); ax.text(0.06, 3.18, "attack-achieved", fontsize=7.6, color=DARK)
ax.set_xscale("log"); tk = [0.05, 0.1, 0.5, 1, 5, 10, 50, 100]
ax.xaxis.set_major_locator(FixedLocator(tk)); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Injected memorization (%)"); ax.set_ylabel(r"$\hat{\varepsilon}_{\mathrm{op}}$ (lower bound)")
ax.set_ylim(-0.3, 6.6); ax.set_title("(a) Detection limit and saturation"); ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.07))
ax = axs[1]
ax.plot([0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5], [0.005, 0.04, 0.39, 0.99, 1, 1, 1, 1, 1, 1], "-o",
        color=BLUE, mfc=BLUE, ms=4, label=r"acs ($n$ = 5,000): $\varepsilon\approx$ 0.1")
ax.plot([0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0],
        [0.005, 0, 0.01, 0.02, 0.0225, 0.1025, 0.215, 0.3225, 0.5875, 0.86, 1, 1], "-s",
        color=PURPLE, mfc=PURPLE, ms=4, label=r"heart ($n$ = 90): $\varepsilon\approx$ 0.5")
ax.axhline(0.8, ls="--", color=GRAY, lw=0.9); ax.text(0.02, 0.83, "power 0.8", fontsize=7.6, color=DARK)
ax.set_xlabel(r"True $\varepsilon$"); ax.set_ylabel(r"$P(\hat{\varepsilon}_{\mathrm{op}}>0)$")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
ax.set_title(r"(b) Detection limit in $\varepsilon$ units"); ax.legend(loc="lower right")
save(fig, "fig_mia_detection")

# =====================================================================
# Fig. 10  Census-scale detection floor (NEW, Phase 10 CSVs)
# =====================================================================
fl = pd.read_csv(os.path.join(SRC, "floor.csv"))
NONE_Y = {"memorization/AGEP": 0.1155, "memorization/DIS": 0.1225, "attribute/DIS": 0.1295}
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.95), constrained_layout=True)
ax = axs[0]
ax.axhspan(0.108, 0.137, color=BAND, lw=0, zorder=0)
ax.axvline(5000, ls=":", color=DARK, lw=0.8)
for key, c, m, lab in [("memorization/AGEP", BLUE, "o", "Memorization, AGEP"),
                       ("memorization/DIS", GREEN, "D", "Memorization, DIS"),
                       ("attribute/DIS", ORANGE, "^", "Attribute-only, DIS")]:
    inst, tgt = key.split("/")
    g = fl[(fl.instrument == inst) & (fl.target == tgt)].sort_values("n")
    det = g[g.AM2_floor.notna()]
    if len(det):
        ax.plot(det.n, det.AM2_floor, "-", marker=m, color=c, mfc=c, ms=4.5, zorder=3, label=lab)
    nd = g[g.AM2_floor.isna()]
    ax.plot(nd.n, [NONE_Y[key]] * len(nd), m, color=c, mfc="white", mec=c, mew=1.1, ms=4.8, ls="", zorder=3,
            label=None if len(det) else lab)
ax.text(1.35e5, 0.1155, r"not detected at $f\leq$ .10", fontsize=7.6, ha="right", va="center", color=DARK)
ax.set_xscale("log"); log_axis(ax, "x", 3, 5); ax.set_xlim(8e2, 1.5e5)
ax.set_ylim(0, 0.137); ax.set_yticks([0, 0.025, 0.05, 0.075, 0.10])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "0" if v == 0 else f"{v:.3f}".rstrip("0")))
ax.set_xlabel("Evaluation records per side, $n$"); ax.set_ylabel("Smallest detected leak fraction $f$")
ax.set_title(r"(a) Detection floor (AM2, $\alpha$ = .05)")
ax.legend(loc="lower left", fontsize=7.6)

ax = axs[1]
ag = sc[(sc.series == "memorization/AGEP") & sc.f.notna()]
ax.axhline(0.05, ls="--", color=RED, lw=1.0)
ax.text(1.0e3, 0.058, r"$\alpha$ = .05", color=RED, fontsize=8, va="bottom")
for f_, c, m, ls, lab in [(0.0, GRAY, "o", "--", "$f$ = 0 (clean)"), (0.005, "#7FB2DE", "v", "-", "$f$ = 0.5%"),
                          (0.01, "#3B86C8", "s", "-", "$f$ = 1%"), (0.02, "#08306B", "D", "-", "$f$ = 2%")]:
    g = ag[np.isclose(ag.f, f_)].sort_values("n")
    ax.plot(g.n, g.p_AM2, ls, marker=m, color=c, mfc=c, ms=4.2, label=lab, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log"); log_axis(ax, "x", 3, 5); log_axis(ax, "y", -4, 0)
ax.set_xlim(8e2, 1.5e5); ax.set_ylim(2e-4, 1.6)
ax.set_xlabel("Evaluation records per side, $n$"); ax.set_ylabel("AM2 $p$-value (memorization, AGEP)")
ax.set_title("(b) The same leak in a larger audit")
ax.legend(loc="lower left", fontsize=7.6)
save(fig, "fig_detection_floor")

# =====================================================================
# Fig. S1 (ESM)  Observed floors with the approximate per-split prediction
# =====================================================================
fig, ax = plt.subplots(figsize=(W1, 3.25), constrained_layout=True)
ax.axhspan(0.108, 0.137, color=BAND, lw=0, zorder=0)
for key, c, m, lab in [("memorization/AGEP", BLUE, "o", "AGEP"), ("memorization/DIS", GREEN, "D", "DIS")]:
    inst, tgt = key.split("/")
    g = fl[(fl.instrument == inst) & (fl.target == tgt)].sort_values("n")
    det = g[g.AM2_floor.notna()]
    ax.plot(det.n, det.AM2_floor, "-", marker=m, color=c, mfc=c, ms=4.3, label=f"{lab}, observed", zorder=3)
    nd = g[g.AM2_floor.isna()]
    ax.plot(nd.n, [NONE_Y[key]] * len(nd), m, color=c, mfc="white", mec=c, mew=1.1, ms=4.6, ls="", zorder=3)
    pr = g[g.fitted_median_per_split_f_star.notna()]
    ax.plot(pr.n, pr.fitted_median_per_split_f_star, "--", color=c, lw=1.0, label=f"{lab}, predicted $f^*$", zorder=2)
ax.set_xscale("log"); log_axis(ax, "x", 3, 5); ax.set_xlim(8e2, 1.5e5)
ax.set_ylim(0, 0.137); ax.set_yticks([0, 0.025, 0.05, 0.075, 0.10])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "0" if v == 0 else f"{v:.3f}".rstrip("0")))
ax.set_xlabel("Evaluation records per side, $n$"); ax.set_ylabel("Leak fraction $f$")
ax.text(1.35e5, 0.1155, r"not detected at $f\leq$ .10", fontsize=7.6, ha="right", va="center", color=DARK)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.2)
save(fig, "figS1_floor_prediction")

print("done:", sorted(os.listdir(OUT)))
