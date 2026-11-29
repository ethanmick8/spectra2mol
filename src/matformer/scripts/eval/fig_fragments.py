"""Main-text fragment figure (main.tex fig:fragments), redrawn from the outputs of fragment_report.py.

  (a) miss rate of each fragment type (top-1 candidate, test instances not recovered) against the number of NIST
      training molecules containing it; logistic trend; fragments recovered less often than their frequency predicts
      (upper end of the 95% Wilson interval below the trend) are outlined, given their interval and named
  (b) what the top-1 candidate is, without and with the molecular formula as input: exact match, CH2 homolog of the
      target, isomer of the target, or other (share of test spectra, seeds pooled)

Inputs (from `fragment_report.py --out results/fragments`): summary.json, fragments_<model>.csv, samples_<model>_*.csv.

    .venv/bin/python -m matformer.scripts.eval.fig_fragments
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": 0.6})
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
INK, MUTED, GRID, AX = "#222222", "#6F6F6F", "#E6E6E6", "#9A9A9A"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CLASS = {"aliphatic": ("acyclic", SERIES[0]), "aromatic": ("aromatic ring", SERIES[1]),
         "aromatic_substituent": ("aromatic-ring substituent", SERIES[2]),
         "non_aromatic_ring": ("aliphatic ring", SERIES[3]),
         "non_aromatic_ring_substituent": ("aliphatic-ring substituent", SERIES[4])}
# readable names for fragments that may be labelled; anything else falls back to its SMILES
NAMES = {("*Cl", "aromatic_substituent"): "aryl Cl", ("*Cl", "aliphatic"): "alkyl Cl",
         ("*Cl", "non_aromatic_ring_substituent"): "Cl on aliphatic ring",
         ("*C#N", "aromatic_substituent"): "aryl C≡N", ("*C#N", "aliphatic"): "alkyl C≡N",
         ("*=O", "aromatic_substituent"): "ring C=O (pyridone, coumarin …)",
         ("*c1cc(*)c(*)c(*)c1", "aromatic"): "1,2,3,5-substituted benzene",
         ("*c1ccc(*)c(*)c1*", "aromatic"): "1,2,3,4-substituted benzene",
         ("*c1cc(*)c(*)cc1*", "aromatic"): "1,2,4,5-substituted benzene",
         ("*S", "aromatic_substituent"): "aryl SH"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AX)
    ax.tick_params(labelsize=6.4, length=2, color=AX)


def title(ax, s):
    ax.set_title(s, fontsize=7.4, loc="left", fontweight="bold", pad=3)


def outcome_shares(fr_dir, model_slug):
    s = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(fr_dir, f"samples_{model_slug}_*.csv")))])
    rel = s.formula_relation.fillna("other")
    out = dict(exact=float(s.exact.mean() * 100),
               homolog=float(((~s.exact) & (rel == "homolog")).mean() * 100),
               isomer=float(((~s.exact) & (rel == "isomer")).mean() * 100),
               other=float(((~s.exact) & (rel == "other")).mean() * 100))
    inc = s[~s.exact]
    out["of_incorrect"] = {k: float((inc.formula_relation.fillna("other") == k).mean() * 100)
                           for k in ("homolog", "isomer", "other")}
    out["n_spectra_pooled"] = int(len(s))
    return out


def fig_pretrain(f, flag, tr_pre, out_path):
    """ESI: miss rate against IBM-MD pretraining support, same style as main panel (a); the fragments flagged
    against NIST training frequency are outlined and named, to show that they are common in pretraining."""
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.95, bottom=0.3)
    x = f.n_pretrain_mol + 1
    xs = np.logspace(0, np.log10(x.max() * 1.6), 200)
    ax.plot(xs, 100 / (1 + np.exp(tr_pre["intercept"] + tr_pre["slope_per_log10"] * np.log10(xs))), color=INK,
            lw=1.0, zorder=2, label="trend (logistic fit)")
    for lab, (name, col) in CLASS.items():
        d = f[f.label == lab]
        if len(d):
            ax.scatter(d.n_pretrain_mol + 1, d.miss, s=6 + 2.2 * d.n_test_inst.clip(upper=60), color=col, alpha=0.75,
                       lw=0.4, ec="white", zorder=3, label=name)
    ys = [97, 88, 79, 70]
    for (_, r), ty in zip(flag.sort_values("miss", ascending=False).iterrows(), ys):
        col = CLASS[r.label][1]
        ax.scatter([r.n_pretrain_mol + 1], [r.miss], s=6 + 2.2 * min(r.n_test_inst, 60), facecolor=col, ec=INK, lw=0.9,
                   zorder=4)
        name = NAMES.get((r.fragment, r.label), r.fragment)
        short = name.replace("-substituted benzene", "-subst. benzene")
        ax.annotate(f"{short}: {int(r.n_pretrain_mol):,}", xy=(r.n_pretrain_mol + 1, r.miss),
                    xytext=(2.0, ty), textcoords="data", fontsize=6.0, color=INK, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color="#8A8A8A", lw=0.5, shrinkA=2, shrinkB=4,
                                    relpos=(1.0, 0.5)), zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(0.8, x.max() * 1.8)
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("IBM-MD pretraining molecules containing the fragment (+1)", fontsize=6.8)
    ax.set_ylabel("miss rate, top-1 (%)", fontsize=6.8)
    style(ax)
    ax.legend(fontsize=5.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
              handletextpad=0.2, columnspacing=1.0, labelspacing=0.3, borderaxespad=0.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_path}.{ext}", dpi=300)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=os.path.join(REPO, "results", "fragments"))
    p.add_argument("--model", default="IR only")
    p.add_argument("--formula-model", default="IR + formula")
    p.add_argument("--min-mol", type=int, default=3, help="min test molecules for a fragment to be plotted")
    p.add_argument("--min-mol-label", type=int, default=3, help="min test molecules for a flagged fragment's label")
    a = p.parse_args(argv)
    slug = lambda s: s.replace(" + ", "_").replace(" ", "_")

    summ = json.load(open(os.path.join(a.dir, "summary.json")))["sp3"][a.model]
    tr = summ["trend_nist_train"]
    f = pd.read_csv(os.path.join(a.dir, f"fragments_{slug(a.model)}.csv"))
    f = f[f.n_test_mol >= a.min_mol].copy()
    f["x"] = f.n_nist_train_mol + 1
    f["miss"] = f.miss_rate_top1 * 100
    flag = f[(f.flag_nist_train == "harder") & (f.n_test_mol >= a.min_mol_label)].sort_values("miss", ascending=False)
    shares = {m: outcome_shares(a.dir, slug(m)) for m in (a.model, a.formula_model)}

    fig = plt.figure(figsize=(7.09, 3.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.05, 1.0], wspace=0.3, left=0.075, right=0.985, top=0.92,
                          bottom=0.27)

    # ------------------------------------------------------------ (a)
    ax = fig.add_subplot(gs[0])
    xs = np.logspace(0, np.log10(f.x.max() * 1.6), 200)
    ax.plot(xs, 100 / (1 + np.exp(tr["intercept"] + tr["slope_per_log10"] * np.log10(xs))), color=INK, lw=1.0,
            zorder=2, label="trend (logistic fit)")
    for lab, (name, col) in CLASS.items():
        d = f[f.label == lab]
        if not len(d):
            continue
        ax.scatter(d.x, d.miss, s=6 + 2.2 * d.n_test_inst.clip(upper=60), color=col, alpha=0.75, lw=0.4,
                   ec="white", zorder=3, label=name)
    for _, r in flag.iterrows():
        col = CLASS[r.label][1]
        lo, hi = (1 - r.recall_wilson_hi) * 100, (1 - r.recall_wilson_lo) * 100
        ax.plot([r.x, r.x], [lo, hi], color=col, lw=1.0, zorder=2.5, solid_capstyle="butt")
        ax.scatter([r.x], [r.miss], s=6 + 2.2 * min(r.n_test_inst, 60), facecolor=col, ec=INK, lw=0.9, zorder=4)
    # labels for flagged fragments, each beside its own point (positions in data coordinates; fallback: to the right)
    place = {"1,2,3,4-substituted benzene": (47, 96, "left"), "1,2,3,5-substituted benzene": (55, 73, "left"),
             "alkyl Cl": (780, 61, "right"), "aryl Cl": (780, 41, "right")}
    for _, r in flag.iterrows():
        name = NAMES.get((r.fragment, r.label), f"{r.fragment} [{CLASS[r.label][0]}]")
        tx, ty, ha = place.get(name, (r.x * 1.35, r.miss + 6, "left"))
        ax.annotate(f"{name}\n{r.miss:.0f}% missed\n(trend {100 - r.expected_recall_nist_train * 100:.0f}%, n = {int(r.n_test_mol)})",
                    xy=(r.x, r.miss), xytext=(tx, ty), textcoords="data", fontsize=6.0, color=INK, va="center",
                    ha=ha, linespacing=1.15,
                    arrowprops=dict(arrowstyle="-", color="#8A8A8A", lw=0.5, shrinkA=1, shrinkB=4), zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(0.8, f.x.max() * 1.8)
    ax.set_ylim(-3, 103)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("NIST training molecules containing the fragment (+1)", fontsize=6.8)
    ax.set_ylabel("miss rate, top-1 (%)", fontsize=6.8)
    style(ax)
    leg = ax.legend(fontsize=6.0, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3,
                    handletextpad=0.2, columnspacing=1.2, labelspacing=0.3, borderaxespad=0.0)
    for h in leg.legend_handles:
        if hasattr(h, "set_sizes"):
            h.set_sizes([16])
    title(ax, "(a) fragment miss rate vs training frequency")

    # ------------------------------------------------------------ (b)
    ax = fig.add_subplot(gs[1])
    cats = [("exact", "exact match", "#2a78d6"), ("homolog", "CH₂ homolog", "#eb6834"),
            ("isomer", "isomer", "#1baf7a"), ("other", "other", "#CFCFCF")]
    models = [a.model, a.formula_model]
    for xi, m in enumerate(models):
        bottom = 0.0
        for key, name, col in cats:
            v = shares[m][key]
            ax.bar(xi, v, bottom=bottom, color=col, width=0.62, ec="white", lw=0.8)
            if v >= 4:
                ax.text(xi, bottom + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=6.4,
                        color="white" if key in ("exact", "homolog") else INK, fontweight="bold")
            bottom += v
    # direct labels for the segments, beside the second bar
    b = 0.0
    for key, name, col in cats:
        v = shares[a.model][key]
        ax.text(-0.42, b + v / 2, name, ha="right", va="center", fontsize=6.2, color=INK)
        b += v
    ax.set_xticks(range(2), ["IR only", "IR + formula"], fontsize=6.6)
    ax.set_xlim(-1.5, 1.45)
    ax.set_ylim(0, 100)
    ax.set_ylabel("share of test spectra (%)", fontsize=6.8)
    style(ax)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    title(ax, "(b) the top-1 candidate is")

    fig_pretrain(f, flag, summ["trend_pretrain"], os.path.join(a.dir, "fig_fragments_pretrain_v3"))
    out = os.path.join(a.dir, "fig_fragments_main_v3")
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    plt.close(fig)
    info = dict(model=a.model, formula_model=a.formula_model, n_fragment_types_plotted=int(len(f)),
                trend=tr, outcome_shares=shares,
                flagged=[dict(fragment=r.fragment, label=r.label, name=NAMES.get((r.fragment, r.label)),
                              n_test_mol=int(r.n_test_mol), n_test_inst=int(r.n_test_inst),
                              miss_pct=round(float(r.miss), 1),
                              miss_wilson_pct=[round(float((1 - r.recall_wilson_hi) * 100), 1),
                                               round(float((1 - r.recall_wilson_lo) * 100), 1)],
                              trend_miss_pct=round(float(100 - r.expected_recall_nist_train * 100), 1),
                              n_nist_train_mol=int(r.n_nist_train_mol), n_pretrain_mol=int(r.n_pretrain_mol))
                         for _, r in flag.iterrows()])
    json.dump(info, open(os.path.join(a.dir, "fig_fragments_main_v3.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
