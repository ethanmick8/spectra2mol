"""Functional-group occlusion analysis: do predictions depend on the diagnostic bands of the groups they contain?

Input: results/pred_figures/per_patch.npz from fig_predictions.py (per NIST test spectrum and 150 cm-1 patch: decoder
cross-attention, occlusion = drop in the top-1 candidate's log-probability when the patch is set to zero absorbance,
band intensity = max absorbance in the patch; plus the target and top-1 SMILES). No model is run here.

For each functional group (SMARTS, matched on the top-1 candidate, i.e. the molecule whose probability occlusion
measures) and each patch, compares spectra whose candidate contains the group with those whose candidate does not:

  share      each quantity normalised to sum to 1 over the 23 patches of a spectrum (occlusion clipped at 0)
  difference mean share with group - mean share without, per patch (percentage points), bootstrap 95% CI
  enrichment share falling in the group's textbook band range(s), with / without (ratio), for occlusion, intensity
             and attention; and how often a band patch is among the 3 patches with the highest occlusion

Writes into --out (default results/pred_figures/):
  fig_fg_occlusion.{pdf,png}           (a) occlusion difference heat map, group x patch, band ranges boxed;
                                       (b) enrichment in the band range: occlusion vs intensity vs attention
  fig_fg_occlusion_profiles.{pdf,png}  per group: difference profiles of the three quantities with 95% CI
  fg_occlusion.csv, fg_occlusion.json  the numbers

    .venv/bin/python -m matformer.scripts.eval.fig_fg_occlusion
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": 0.6})
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
INK, MUTED = "#222222", "#6F6F6F"
C_OCC, C_INT, C_ATT = "#1D3557", "#9A9A9A", "#E08A2E"

# name, SMARTS, textbook gas-phase band range(s) in cm-1 (primary diagnostic bands only)
GROUPS = [
    ("O–H (alcohol, phenol)", "[OX2H1][#6;!$(C=O)]", [(3550, 3700)]),
    ("N–H (amine, aniline)", "[NX3;H1,H2;!$(NC=O)]", [(3300, 3500)]),
    ("carboxylic acid", "[CX3](=O)[OX2H1]", [(3500, 3650), (1740, 1800)]),
    ("nitrile", "C#N", [(2200, 2270)]),
    ("isothiocyanate", "N=C=S", [(2000, 2200)]),
    ("carbonyl (any)", "[CX3]=[OX1]", [(1650, 1850)]),
    ("ester", "[#6][CX3](=O)[OX2][#6]", [(1735, 1780), (1150, 1300)]),
    ("ketone", "[#6][CX3](=O)[#6]", [(1700, 1750)]),
    ("amide", "C(=O)N", [(1650, 1750)]),
    ("alkene", "[CX3]=[CX3]", [(1620, 1680), (880, 1000)]),
    ("aromatic ring", "a1aaaaa1", [(1450, 1620), (680, 900)]),
    ("nitro", "[N+](=O)[O-]", [(1500, 1580), (1320, 1380)]),
    ("ether", "[OD2]([#6;!$(C=O)])[#6;!$(C=O)]", [(1050, 1150)]),
    ("C–Cl", "[Cl]", [(550, 850)]),
]


def shares(X, clip=False):
    X = np.clip(X, 0, None) if clip else X
    s = X.sum(1, keepdims=True)
    return np.divide(X, s, out=np.zeros_like(X, dtype=float), where=s > 0)


def boot_diff(a, b, n=2000, seed=0):
    """Bootstrap 95% CI of mean(a) - mean(b) along axis 0 (molecules), resampling each group."""
    rng = np.random.default_rng(seed)
    d = np.empty((n,) + a.shape[1:])
    for k in range(n):
        d[k] = a[rng.integers(0, len(a), len(a))].mean(0) - b[rng.integers(0, len(b), len(b))].mean(0)
    return np.quantile(d, 0.025, axis=0), np.quantile(d, 0.975, axis=0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-patch", default=os.path.join(REPO, "results", "pred_figures", "per_patch.npz"))
    p.add_argument("--out", default=os.path.join(REPO, "results", "pred_figures"))
    p.add_argument("--match-on", choices=["top1", "target"], default="top1")
    p.add_argument("--min-n", type=int, default=12)
    a = p.parse_args(argv)

    z = np.load(a.per_patch)
    A, O, I, wn, P = z["attention"], z["occlusion"], z["intensity"], z["wavenumbers"], int(z["patch"])
    hit = z["hit"]
    n, T = O.shape
    edges = wn[:T * P].reshape(T, P)
    lo, hi = edges.min(1), edges.max(1)
    centers = (lo + hi) / 2
    S = dict(occlusion=shares(O, clip=True), intensity=shares(I), attention=shares(A))
    mols = [Chem.MolFromSmiles(s) for s in z[a.match_on]]
    order = np.argsort(-centers)                          # high to low wavenumber, as spectra are plotted

    rows, prof = [], {}
    for name, smarts, bands in GROUPS:
        q = Chem.MolFromSmarts(smarts)
        has = np.array([m is not None and m.HasSubstructMatch(q) for m in mols])
        if has.sum() < a.min_n:
            continue
        band = np.array([any(l < b_hi and h > b_lo for b_lo, b_hi in bands) for l, h in zip(lo, hi)])
        r = dict(group=name, n_with=int(has.sum()), n_without=int((~has).sum()),
                 band=" & ".join(f"{b_lo}–{b_hi}" for b_lo, b_hi in bands),
                 band_patches=int(band.sum()), uniform_share=float(band.mean()))
        prof[name] = dict(band=band)
        for q_name, X in S.items():
            w, wo = X[has], X[~has]
            diff = w.mean(0) - wo.mean(0)
            ci = boot_diff(w, wo)
            prof[name][q_name] = (diff, ci)
            bw, bwo = w[:, band].sum(1), wo[:, band].sum(1)
            lo_ci, hi_ci = boot_diff(bw[:, None], bwo[:, None])
            r[f"{q_name}_band_share_with"] = float(bw.mean())
            r[f"{q_name}_band_share_without"] = float(bwo.mean())
            r[f"{q_name}_band_diff_pp"] = float((bw.mean() - bwo.mean()) * 100)
            r[f"{q_name}_band_diff_ci_pp"] = [float(lo_ci[0] * 100), float(hi_ci[0] * 100)]
            r[f"{q_name}_band_ratio"] = float(bw.mean() / max(bwo.mean(), 1e-12))
        top3 = np.argsort(-np.clip(O, 0, None), 1)[:, :3]
        in_top3 = np.array([band[t].any() for t in top3])
        r["occlusion_top3_band_with"] = float(in_top3[has].mean())
        r["occlusion_top3_band_without"] = float(in_top3[~has].mean())
        bo = S["occlusion"][:, band].sum(1)
        r["occlusion_band_share_correct"] = float(bo[has & (hit == 1)].mean()) if (has & (hit == 1)).any() else None
        r["occlusion_band_share_incorrect"] = float(bo[has & (hit != 1)].mean()) if (has & (hit != 1)).any() else None
        r["n_correct"] = int((has & (hit == 1)).sum())
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "fg_occlusion.csv"), index=False)
    json.dump(dict(match_on=a.match_on, n_spectra=int(n), groups=rows), open(os.path.join(a.out, "fg_occlusion.json"),
                                                                             "w"), indent=1)

    # ---------------- figure 1: heat map + enrichment
    names = [r["group"] for r in rows]
    D = np.array([prof[g]["occlusion"][0][order] * 100 for g in names])
    vmax = np.quantile(np.abs(D), 0.98)
    fig = plt.figure(figsize=(7.09, 0.25 * len(names) + 1.35))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.1, 1.25], height_ratios=[1, 0.035], wspace=0.06, hspace=0.38,
                          left=0.2, right=0.985, top=0.92, bottom=0.11)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(D, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    for r_, g in enumerate(names):
        b = prof[g]["band"][order]
        for c_ in np.where(b)[0]:
            ax.add_patch(Rectangle((c_ - 0.5, r_ - 0.5), 1, 1, fill=False, ec=INK, lw=1.0))
    ax.set_yticks(range(len(names)), [f"{g} ({r['n_with']})" for g, r in zip(names, rows)], fontsize=6.6)
    ticks = [3500, 3000, 2500, 2000, 1500, 1000, 500]
    cs = centers[order]
    ax.set_xticks([np.interp(t, cs[::-1], np.arange(T)[::-1]) for t in ticks], [str(t) for t in ticks], fontsize=6.6)
    ax.set_xlabel("wavenumber (cm$^{-1}$)", fontsize=7.2, fontweight="bold")
    ax.tick_params(length=2)
    ax.set_title("(a) occlusion share, with group − without (pp)", fontsize=7.6, loc="left", fontweight="bold")
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[1, 0]), orientation="horizontal")
    cb.ax.tick_params(labelsize=6.2, length=2)
    cb.set_label("percentage points; boxes: textbook band range", fontsize=6.4)

    ax2 = fig.add_subplot(gs[0, 1])
    y = np.arange(len(names))
    for k, (q_name, col, mk) in enumerate([("occlusion", C_OCC, "o"), ("intensity", C_INT, "s"),
                                            ("attention", C_ATT, "^")]):
        ax2.scatter([r[f"{q_name}_band_ratio"] for r in rows], y + (k - 1) * 0.22, s=13, color=col, marker=mk,
                    label=q_name, zorder=3, lw=0)
    ax2.axvline(1, color=MUTED, lw=0.6, ls="--")
    ax2.set_xscale("log")
    ax2.set_ylim(len(names) - 0.5, -0.5)
    ax2.set_yticks(y, [])
    ax2.set_xlabel("band share, with / without", fontsize=7, fontweight="bold")
    ax2.tick_params(labelsize=6.4, length=2)
    ax2.set_title("(b) enrichment in band", fontsize=7.6, loc="left", fontweight="bold")
    ax2.legend(fontsize=6, frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    ax2.grid(axis="y", color="#EEEEEE", lw=0.5)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_fg_occlusion.{ext}"), dpi=300)
    plt.close(fig)

    # ---------------- figure 2: per-group profiles
    nc = 3
    nr = int(np.ceil(len(names) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(7.09, 1.35 * nr + 0.3), sharex=True)
    axs = np.atleast_2d(axs)
    for k, g in enumerate(names):
        ax = axs[k // nc, k % nc]
        b = prof[g]["band"]
        for t in np.where(b)[0]:
            ax.axvspan(lo[t], hi[t], color="#EDEDED", lw=0, zorder=0)
        for q_name, col in (("intensity", C_INT), ("attention", C_ATT), ("occlusion", C_OCC)):
            d, (l, h) = prof[g][q_name]
            ax.plot(centers, d * 100, color=col, lw=1.0 if q_name == "occlusion" else 0.8, zorder=3)
            if q_name == "occlusion":
                ax.fill_between(centers, l * 100, h * 100, color=col, alpha=0.18, lw=0, zorder=2)
        ax.axhline(0, color=MUTED, lw=0.5)
        ax.set_xlim(wn.max(), wn.min())
        ax.set_title(f"{g} (n = {rows[k]['n_with']})", fontsize=6.8, fontweight="bold", loc="left", pad=2)
        ax.tick_params(labelsize=6, length=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for k in range(len(names), nr * nc):
        axs[k // nc, k % nc].axis("off")
    for c in range(nc):
        axs[-1, c].set_xlabel("wavenumber (cm$^{-1}$)", fontsize=6.6)
    for r_ in range(nr):
        axs[r_, 0].set_ylabel("Δ share (pp)", fontsize=6.6)
    handles = [plt.Line2D([], [], color=C_OCC, lw=1.2), plt.Line2D([], [], color=C_INT, lw=1),
               plt.Line2D([], [], color=C_ATT, lw=1), Rectangle((0, 0), 1, 1, color="#EDEDED")]
    fig.legend(handles, ["occlusion (95% CI)", "band intensity", "attention", "textbook band range"],
               loc="upper center", ncol=4, fontsize=6.6, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.6, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_fg_occlusion_profiles.{ext}"), dpi=300)
    plt.close(fig)

    cols = ["group", "n_with", "band", "occlusion_band_share_with", "occlusion_band_share_without", "occlusion_band_ratio",
            "intensity_band_ratio", "attention_band_ratio", "occlusion_band_diff_pp", "occlusion_band_diff_ci_pp",
            "occlusion_top3_band_with", "occlusion_top3_band_without", "n_correct", "occlusion_band_share_correct",
            "occlusion_band_share_incorrect"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
