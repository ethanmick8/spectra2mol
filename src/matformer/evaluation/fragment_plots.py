"""Figures for the fragment-level error analysis (``evaluation.fragments``).

All functions take the tables produced by ``evaluation.fragments`` and write one PDF
(and a PNG preview). Sizes follow the RSC two-column layout (8.3 cm single, 17.1 cm
double column).
"""
from __future__ import annotations

import io
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402

from .fragments import ERROR_DISPLAY, SP3_LABEL_DISPLAY  # noqa: E402

SINGLE, DOUBLE = 3.27, 6.73
# Okabe–Ito
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
LABEL_COLORS = dict(zip(["aliphatic", "aromatic", "aromatic_substituent", "non_aromatic_ring",
                         "non_aromatic_ring_substituent"], PALETTE))
CAT_COLORS = {
    "exact": "#009E73", "same_fragments": "#56B4E9", "one_swap": "#0072B2",
    "missing_only": "#E69F00", "extra_only": "#F0E442", "multiple": "#D55E00",
    "no_valid": "#999999",
}

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.rsplit(".", 1)[0] + ".png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def fragment_image(smiles: str, size=(130, 80)) -> Optional[np.ndarray]:
    """RDKit depiction of a fragment (attachment points drawn as '*')."""
    from PIL import Image
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    o = d.drawOptions()
    o.padding = 0.08
    o.fixedBondLength = 40
    o.minFontSize = 16
    o.bondLineWidth = 2
    o.dummiesAreAttachments = False
    try:
        rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    except Exception:
        return None
    d.FinishDrawing()
    return np.asarray(Image.open(io.BytesIO(d.GetDrawingText())).convert("RGBA"))


SHORT_LABEL = {"aliphatic": "acyc", "aromatic": "ar", "aromatic_substituent": "ar-sub",
               "non_aromatic_ring": "ring", "non_aromatic_ring_substituent": "ring-sub"}


def _frag_label(row) -> str:
    return f"{row.fragment}  ({SP3_LABEL_DISPLAY.get(row.label, row.label)})"


# ---------------------------------------------------------------------------
# Panel builders
# ---------------------------------------------------------------------------

def panel_frequency(ax, ft: pd.DataFrame, x_col: str, x_label: str, trend: Sequence[float],
                    min_mol: int = 3, n_label: int = 6, draw: bool = True, legend: bool = True):
    """Miss rate (1 − top-1 recall) of each fragment type vs its training support, with
    the fitted logistic trend; fragments whose 95% Wilson interval lies above the trend
    ("harder than their support predicts") are drawn above the panel."""
    d = ft[ft.n_test_mol >= min_mol].copy()
    x = d[x_col].to_numpy(float) + 1
    y = 1 - d.recall_top1.to_numpy(float)
    lo, hi = 1 - d.recall_wilson_hi.to_numpy(float), 1 - d.recall_wilson_lo.to_numpy(float)
    sizes = 4 + 2.2 * d.n_test_inst.to_numpy(float)
    for lab, col in LABEL_COLORS.items():
        m = (d.label == lab).to_numpy()
        if not m.any():
            continue
        ax.vlines(x[m], lo[m], hi[m], color=col, alpha=0.18, lw=0.6, zorder=1)
        ax.scatter(x[m], y[m], s=sizes[m], color=col, alpha=0.8, edgecolor="white", lw=0.4,
                   label=SP3_LABEL_DISPLAY[lab], zorder=2)
    xs = np.logspace(0, np.log10(x.max() * 1.3), 200)
    a, b = trend
    ax.plot(xs, 1 - 1 / (1 + np.exp(-(a + b * np.log10(xs)))), color="0.2", lw=1, zorder=3,
            label="logistic trend")
    ax.set_xscale("log")
    ax.set_xlim(0.8, x.max() * 1.4)
    ax.set_xlabel(x_label)
    ax.set_ylabel("miss rate of fragment (top-1)")
    ax.set_ylim(-0.03, 1.03)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    if legend:
        ax.legend(frameon=False, loc="upper right", fontsize=5.3, markerscale=0.6,
                  handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3)

    flagged = d[(d.flag == "harder") & (d.n_test_mol >= max(min_mol, 5))]
    flagged = flagged.sort_values("n_test_inst", ascending=False).head(n_label)
    flagged = flagged.sort_values(x_col)
    if flagged.empty:
        return ax
    lx0, lx1 = np.log10(ax.get_xlim())
    k = len(flagged)
    slots = [0.5] if k == 1 else list(np.linspace(0.1, 0.9, k))
    for (_, r), sx in zip(flagged.iterrows(), slots):
        px, py = r[x_col] + 1, 1 - r.recall_top1
        tx = 10 ** (lx0 + sx * (lx1 - lx0))
        img = fragment_image(r.fragment) if draw else None
        col = LABEL_COLORS.get(r.label, "0.5")
        arrow = dict(arrowstyle="-", color="0.55", lw=0.5, shrinkA=0, shrinkB=2)
        if img is not None:
            ab = AnnotationBbox(OffsetImage(img, zoom=0.25), (px, py), xybox=(tx, 1.17),
                                xycoords="data", boxcoords=("data", "axes fraction"),
                                frameon=True, pad=0.05, bboxprops=dict(ec=col, lw=0.6),
                                arrowprops=arrow, annotation_clip=False)
            ax.add_artist(ab)
            ax.annotate(f"{100 * (1 - r.recall_top1):.0f}% (n={int(r.n_test_inst)})", (tx, 1.315),
                        xycoords=("data", "axes fraction"), ha="center", va="bottom",
                        fontsize=5.3, color="0.25", annotation_clip=False)
        else:
            ax.annotate(f"{r.fragment}\n{100 * (1 - r.recall_top1):.0f}% (n={int(r.n_test_inst)})",
                        (px, py), xytext=(tx, 1.12), textcoords=("data", "axes fraction"),
                        ha="center", fontsize=5.5, arrowprops=arrow, annotation_clip=False)
    return ax


def panel_error_composition(ax, samples: Dict[str, List[pd.DataFrame]], split_same=True):
    """Stacked bars: what the top-1 candidate gets wrong, as a share of test spectra
    (mean over seeds)."""
    cats = ["exact", "same_fragments", "one_swap", "missing_only", "extra_only", "multiple", "no_valid"]
    names = list(samples)
    left = np.zeros(len(names))
    for c in cats:
        vals = np.array([np.mean([(s.category == c).mean() for s in samples[n]]) for n in names])
        if c == "no_valid" and not vals.any():
            continue
        ax.barh(names, vals, left=left, color=CAT_COLORS[c], edgecolor="white", lw=0.5,
                label=ERROR_DISPLAY[c], height=0.6)
        if split_same and c == "same_fragments":
            hom = np.array([np.mean([((s.category == c) & (s.formula_relation == "homolog")).mean()
                                     for s in samples[n]]) for n in names])
            ax.barh(names, hom, left=left, color="none", edgecolor="white", hatch="////", lw=0,
                    height=0.6, label="… of which CH$_2$ homologs")
        for i, v in enumerate(vals):
            if v >= 0.06:
                ax.text(left[i] + v / 2, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if c in ("exact", "one_swap", "multiple") else "black")
        left += vals
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("share of test spectra (top-1 candidate)")
    ax.invert_yaxis()
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.55),
              handlelength=1.2, columnspacing=0.8, fontsize=5.8)
    return ax


def panel_compare(ax, cmp: pd.DataFrame, name_a: str, name_b: str, fragments: Sequence[tuple],
                  colors=("0.35", PALETTE[1])):
    """Dumbbell: top-1 recall of selected fragments under model A and model B, with the
    paired bootstrap 95% CI of the difference shown as a bar around B."""
    d = cmp.set_index(["fragment", "label"]).loc[list(fragments)].reset_index()
    d = d.sort_values("recall_A")
    yy = np.arange(len(d))
    ma, mb = 1 - d.recall_A.to_numpy(), 1 - d.recall_B.to_numpy()
    ax.hlines(yy, np.minimum(ma, mb), np.maximum(ma, mb), color="0.75", lw=1.5, zorder=1)
    ax.scatter(ma, yy, color=colors[0], s=18, zorder=2, label=name_a)
    ax.scatter(mb, yy, color=colors[1], s=18, zorder=3, label=name_b)
    sig = (d.delta_lo > 0) | (d.delta_hi < 0)
    labels = [f"{r.fragment}  [{SHORT_LABEL.get(r.label, r.label)}, {r.n_test_inst}]"
              + (" *" if s else "") for (_, r), s in zip(d.iterrows(), sig)]
    ax.set_yticks(yy, labels, fontsize=5.5)
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlabel("miss rate (top-1)")
    ax.set_title("fragment  [class, test instances]", fontsize=6, loc="right", color="0.3")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlim(-0.03, 1.0)
    ax.legend(frameon=False, loc="lower right", handletextpad=0.1)
    return ax


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def figure_main(ft_ref: pd.DataFrame, x_col: str, x_label: str, trend: Sequence[float],
                samples: Dict[str, List[pd.DataFrame]], cmp: Optional[pd.DataFrame],
                names: Sequence[str], compare_fragments: Sequence[tuple], path: str,
                min_mol: int = 3, n_label: int = 6, draw: bool = True):
    """Candidate main-text figure: (A) fragment miss rate vs training support,
    (B) per-fragment comparison of two models, (C) composition of top-1 errors."""
    has_b = cmp is not None and len(compare_fragments)
    fig = plt.figure(figsize=(DOUBLE, 4.3))
    gs = fig.add_gridspec(2, 2 if has_b else 1, width_ratios=[1.5, 1] if has_b else None,
                          height_ratios=[2.5, 0.75], hspace=0.75, wspace=0.62)
    axA = fig.add_subplot(gs[0, 0])
    panel_frequency(axA, ft_ref, x_col, x_label, trend, min_mol, n_label, draw)
    axA.set_title("A", loc="left", fontweight="bold", x=-0.13, y=1.3)
    if has_b:
        axB = fig.add_subplot(gs[0, 1])
        panel_compare(axB, cmp, names[0], names[1], compare_fragments)
        axB.set_title("B", loc="left", fontweight="bold", x=-0.75, y=1.3)
    axC = fig.add_subplot(gs[1, :])
    panel_error_composition(axC, samples)
    axC.set_title("C", loc="left", fontweight="bold", x=-0.08)
    _save(fig, path)


def figure_class_prf(tables: Dict[str, pd.DataFrame], path: str, display=SP3_LABEL_DISPLAY,
                     title: str = ""):
    """Per-class micro precision / recall / F1 (top-1) with molecule-bootstrap CIs."""
    names = list(tables)
    classes = list(tables[names[0]]["class"])
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 0.32 * len(classes) + 0.9), sharey=True)
    off = np.linspace(-0.18, 0.18, len(names)) if len(names) > 1 else [0.0]
    for ax, met in zip(axes, ["recall", "precision", "f1"]):
        for k, n in enumerate(names):
            t = tables[n].set_index("class").reindex(classes)
            yy = np.arange(len(classes)) + off[k]
            ax.errorbar(t[met], yy, xerr=[t[met] - t[f"{met}_lo"], t[f"{met}_hi"] - t[met]],
                        fmt="o", ms=3, lw=0.8, color=PALETTE[k], label=n)
        ax.set_title({"f1": "F$_1$"}.get(met, met) + " (top-1)")
        ax.set_xlim(0, 1)
        ax.grid(axis="x", lw=0.3, alpha=0.5)
    t0 = tables[names[0]].set_index("class").reindex(classes)
    axes[0].set_yticks(np.arange(len(classes)),
                       [f"{display.get(c, c)} (n={int(n)})" for c, n in zip(classes, t0.n_test_inst)])
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False, loc="lower right")
    if title:
        fig.suptitle(title, y=1.02)
    _save(fig, path)


def figure_oracle_curve(samples: Dict[str, List[pd.DataFrame]], path: str, ks=(1, 3, 5, 10)):
    """Mean fragment recall of the best of the first k candidates (upper bound) vs k,
    next to exact Top-k accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE * 0.75, 2.0))
    for i, (n, ss) in enumerate(samples.items()):
        fr = np.array([[s[f"oracle{k}_recall"].mean() for k in ks] for s in ss])
        ex = np.array([[((s.hit_rank.notna()) & (s.hit_rank <= k)).mean() for k in ks] for s in ss])
        for ax, v in zip(axes, [fr, ex]):
            ax.errorbar(ks, v.mean(0), yerr=v.std(0, ddof=1) if len(v) > 1 else None, marker="o",
                        ms=3, lw=1, color=PALETTE[i], label=n, capsize=2)
    axes[0].set_ylabel("mean fragment recall,\nbest of first k (upper bound)")
    axes[1].set_ylabel("exact-match Top-k")
    for ax in axes:
        ax.set_xlabel("k (distinct valid candidates)")
        ax.set_xticks(ks)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(lw=0.3, alpha=0.5)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def figure_incorrect_recall(samples: Dict[str, List[pd.DataFrame]], path: str):
    """Distribution of fragment recall and of the fragment-count error for incorrect
    top-1 candidates (seeds pooled)."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE * 0.75, 2.0))
    bins = np.linspace(0, 1, 11)
    for i, (n, ss) in enumerate(samples.items()):
        w = pd.concat([s[~s.exact] for s in ss])
        axes[0].hist(w.recall.dropna(), bins=bins, histtype="step", lw=1.2, color=PALETTE[i],
                     weights=np.full(w.recall.notna().sum(), 1 / w.recall.notna().sum()), label=n)
        dd = w.frag_count_delta.dropna().clip(-4, 4)
        vals, cnt = np.unique(dd, return_counts=True)
        axes[1].bar(vals + (i - (len(samples) - 1) / 2) * 0.35, cnt / cnt.sum(), width=0.35,
                    color=PALETTE[i], label=n)
    axes[0].set_xlabel("fragment recall of incorrect top-1")
    axes[0].set_ylabel("share of incorrect top-1")
    axes[1].set_xlabel("fragments in candidate − in target (clipped ±4)")
    axes[0].legend(frameon=False, loc="upper left")
    for ax in axes:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.tight_layout()
    _save(fig, path)


def figure_swaps(swaps: pd.DataFrame, path: str, top: int = 15):
    """Most frequent single-fragment substitutions (missed → predicted instead)."""
    d = swaps.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(SINGLE * 1.25, 0.2 * len(d) + 0.6))
    lab = [f"{a}  →  {b}" for a, b in zip(d.missed, d.predicted)]
    ax.barh(lab, d["count_per_seed"], color=PALETTE[0])
    ax.set_xlabel("top-1 candidates per seed")
    ax.tick_params(axis="y", labelsize=5.8)
    _save(fig, path)
