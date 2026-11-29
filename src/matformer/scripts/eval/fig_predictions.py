"""Prediction figures 3 and 4 of the paper (fig:mol_preds_attention, fig:mol_preds_top5) for the headline model.

Fetches what it needs from the cluster if it is not already local (read-only `kubectl cp`; nothing on the cluster is
modified), then runs on CPU:

  inputs/<run>_test_predictions.parquet   test predictions saved by the run (beam 50) (cluster: outputs/predictions/<run>)
  ~/.cache/matformer/checkpoints/<run>.ckpt  best checkpoint                          (cluster: outputs/checkpoints/<run>)

Candidates come from the true beam-10 decode in results/rerank_tta/beam10/ when present (the decode behind Table 1),
otherwise from the cluster predictions truncated to 10 beams.

Writes into --out (default results/pred_figures/):

  fig_mol_preds_top5.{pdf,png}            target + top-5 distinct valid candidates (beam order, no re-ranking);
                                          empty slots = the beam held fewer distinct molecules
  fig_mol_preds_top5_fullrows.{pdf,png}   same, picks restricted to spectra with >= 5 distinct candidates
  fig_mol_preds_attention.{pdf,png}       3 spectra (correct / near miss / failure): cross-attention over patches
  fig_mol_preds_attention_occlusion.{pdf,png}  same examples, attention strip vs occlusion strip (ESI candidate)
  fig_attention_diagnostics.{pdf,png}     test-set check of what attention tracks (ESI candidate)
  per_patch.npz                           attention, occlusion and band intensity per test spectrum and patch
  examples.json                           chosen examples, accuracies and the diagnostics quoted in the text

Definitions (all per test spectrum, on the model's own top-1 candidate, teacher forced):
  attention  decoder cross-attention to the 23 patch positions, averaged over heads, the 4 decoder layers and all
             generated tokens (the fused memory keeps one position per patch, so positions map to wavenumber ranges)
  occlusion  drop in the candidate's total log-probability when one patch is set to zero absorbance
  intensity  maximum absorbance within the patch

    .venv/bin/python -m matformer.scripts.eval.fig_predictions --run cv8c2zxy
"""
import argparse
import json
import os
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.stats import spearmanr

from matformer.scripts.eval.paper_figures import load, mol, mw, outcome_table, tanimoto

OK, BAD, INK, MUTED, FRAME = "#2E8B57", "#B04A4A", "#222222", "#6F6F6F", "#CFCFCF"
ATT = LinearSegmentedColormap.from_list("att", ["#FFFFFF", "#F6D7B0", "#E08A2E", "#8C3B0C"])
OCC = LinearSegmentedColormap.from_list("occ", ["#FFFFFF", "#D6E4F2", "#4C72B0", "#1D3557"])
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.linewidth": 0.6})
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
CKPT_DIR = os.path.expanduser("~/.cache/matformer/checkpoints")


# ---------------------------------------------------------------- fetching
def worker_pod():
    out = subprocess.run(["kubectl", "get", "pods", "-o", "name"], capture_output=True, text=True, check=True).stdout
    pods = [p.split("/", 1)[1] for p in out.split() if "worker" in p]
    if not pods:
        raise RuntimeError("no Ray worker pod found (kubectl get pods)")
    return pods[0]


def fetch(remote, local, pod):
    if os.path.exists(local) and os.path.getsize(local) > 0:
        return local
    os.makedirs(os.path.dirname(local), exist_ok=True)
    tmp = local + ".part"
    print(f"fetching {remote} -> {local}", flush=True)
    subprocess.run(["kubectl", "cp", "-c", "ray-worker", f"{pod}:{remote}", tmp], check=True,
                   stdout=subprocess.DEVNULL)
    os.replace(tmp, local)
    return local


# ---------------------------------------------------------------- molecule drawing
def mol_png(s, w=900, h=700, bond=60, crop=True, bg="#FFFFFF"):
    """RDKit depiction on white; with crop=True trimmed to the drawing so it can fill its cell."""
    m = mol(s)
    if m is None:
        return None
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions()
    o.fixedBondLength = bond
    o.bondLineWidth = 3
    o.minFontSize = 30
    o.maxFontSize = 38
    o.padding = 0.03
    o.clearBackground = True
    o.setBackgroundColour(matplotlib.colors.to_rgba(bg))
    rdMolDraw2D.PrepareAndDrawMolecule(d, m)
    d.FinishDrawing()
    import io
    from PIL import Image, ImageChops
    img = Image.open(io.BytesIO(d.GetDrawingText())).convert("RGB")
    if crop:
        bb = ImageChops.difference(img, Image.new("RGB", img.size, bg)).getbbox()
        if bb:
            pad = 10
            img = img.crop((max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, w), min(bb[3] + pad, h)))
        # cap the zoom: pad small drawings up to a minimum canvas (cell aspect ~1.3) so that small molecules are
        # not blown up far beyond the scale of larger ones (keeps bond widths and labels comparable)
        mw_, mh_ = 600, 460
        if img.width < mw_ and img.height < mh_:
            canvas = Image.new("RGB", (mw_, mh_), bg)
            canvas.paste(img, ((mw_ - img.width) // 2, (mh_ - img.height) // 2))
            img = canvas
    return img


def mol_cell(ax, s, title, edge=None, sub=None, title_color=INK, fs=7.0, frame_lw=None, bg="#FFFFFF"):
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor(bg)
    img = mol_png(s, bg=bg)
    if img is not None:
        ax.imshow(img, interpolation="antialiased")
        ax.set_aspect("equal", adjustable="datalim")     # keep the cell frame fixed, centre the molecule in it
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(edge or FRAME)
        sp.set_linewidth(frame_lw or (2.2 if edge else 0.7))
    ax.set_title(title, fontsize=fs, color=title_color, pad=2.0, fontweight="bold")
    if sub:
        ax.text(0.5, -0.04, sub, transform=ax.transAxes, ha="center", va="top", fontsize=fs - 1.6, color=MUTED,
                family="DejaVu Sans Mono")


def short(s, n=24):
    return s if len(s) <= n else s[:n - 1] + "…"


# ---------------------------------------------------------------- per-patch quantities
@torch.no_grad()
def per_patch(m, dm, spec, smiles, T, P, bs=32):
    """Attention, occlusion (Δ log p) and intensity per patch for each spectrum, on its own top-1 candidate."""
    from matformer.utils.tokenization import tokenize_smiles_list
    pad = dm.tokenizer.pad_token_id
    layers = m.transformer_decoder.layers
    n = len(spec)
    A, O = np.zeros((n, T)), np.zeros((n, T))

    def logp(x, ids):
        logits = m(x, ids[:, :-1])[0]
        lp = torch.log_softmax(logits.float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
        return (lp * (ids[:, 1:] != pad)).sum(1)

    ids_all = torch.stack(list(tokenize_smiles_list(list(smiles), dm.tokenizer, dm.max_smiles_len)))
    for l in layers:
        l.need_weights = True
    try:
        for i in range(0, n, bs):
            x, ids = spec[i:i + bs], ids_all[i:i + bs]
            attn = m(x, ids[:, :-1])[1]                               # [b, L, n_mem]
            mask = (ids[:, 1:] != pad).float()[..., None]
            A[i:i + bs] = ((attn * mask).sum(1) / mask.sum(1))[:, -T:].numpy()
    finally:
        for l in layers:
            l.need_weights = False
            l.last_attn_weights = None
    for i in range(n):
        x = spec[i:i + 1].repeat(T + 1, 1)
        for t in range(T):
            x[t + 1, t * P:(t + 1) * P] = 0.0
        lp = logp(x, ids_all[i:i + 1].repeat(T + 1, 1))
        O[i] = (lp[0] - lp[1:]).numpy()
    I = spec[:, :T * P].reshape(n, T, P).amax(-1).numpy()
    return A, O, I


def diagnostics(A, O, I):
    sp = lambda X, Y: np.array([spearmanr(x, y).statistic for x, y in zip(X, Y)])
    prior = A.mean(0)
    H = -(A / A.sum(1, keepdims=True) * np.log(A / A.sum(1, keepdims=True) + 1e-12)).sum(1) / np.log(A.shape[1])
    d = dict(
        attention_vs_intensity=sp(A, I), occlusion_vs_intensity=sp(O, I), attention_vs_occlusion=sp(A, O),
        attention_vs_mean_profile=sp(A, np.repeat(prior[None], len(A), 0)),
        attention_entropy_norm=H,
        attention_top3_overlap_occlusion=np.array([len(set(np.argsort(-a)[:3]) & set(np.argsort(-o)[:3])) / 3
                                                   for a, o in zip(A, O)]))
    rng = np.random.default_rng(0)
    d["chance_top3_overlap"] = np.array([len(set(rng.choice(A.shape[1], 3, replace=False))
                                             & set(rng.choice(A.shape[1], 3, replace=False))) / 3
                                         for _ in range(5000)])
    return d, prior


# ---------------------------------------------------------------- figures
TGT_BG, TGT_EDGE = "#E6ECF5", "#3B4F6B"
OK_BG = "#E3F1E8"                                   # light tint of OK, for correct candidates


def fig_top5(tab, rows, labels, path):
    """Target (shaded, set apart) + top-5 distinct valid candidates in beam order; empty slots shown as such."""
    n = len(rows)
    rh = 1.08
    fig = plt.figure(figsize=(7.09, rh * n + 0.30))
    gs = fig.add_gridspec(n, 7, width_ratios=[1, 0.10, 1, 1, 1, 1, 1], left=0.035, right=0.997,
                          top=1 - 0.40 / (rh * n + 0.30), bottom=0.006, wspace=0.07, hspace=0.30)
    head = []                                            # first-row axes, for the column headers
    for r, (i, lab) in enumerate(zip(rows, labels)):
        row = tab.loc[i]
        ax0 = fig.add_subplot(gs[r, 0])
        if r == 0:
            head.append(ax0)
        mol_cell(ax0, row["target"], f"{mw(row['target']):.0f} Da", TGT_EDGE, fs=6.6, frame_lw=1.6, bg=TGT_BG,
                 title_color=TGT_EDGE)
        ax0.text(-0.07, 0.5, lab, transform=ax0.transAxes, rotation=90, ha="right", va="center",
                 fontsize=6.6, fontweight="bold", color=MUTED)
        for k in range(5):
            ax = fig.add_subplot(gs[r, k + 2])
            if r == 0:
                head.append(ax)
            if k >= len(row["cands"]):
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color(FRAME); sp.set_linestyle((0, (2, 2))); sp.set_linewidth(0.6)
                ax.set_title(f"#{k + 1}", fontsize=6.6, color=MUTED, pad=2.0, fontweight="bold")
                ax.text(0.5, 0.5, "no further\ndistinct\ncandidate", transform=ax.transAxes, ha="center",
                        va="center", fontsize=5.8, color=MUTED, style="italic")
                continue
            c = row["cands"][k]
            hit = row["hit"] == k + 1
            d = mw(c) - mw(row["target"])
            t = f"#{k + 1} ✓" if hit else (f"#{k + 1}  T={tanimoto(row['target'], c):.2f}"
                                           + (f", {d:+.0f} Da" if abs(d) > 0.5 else ""))
            mol_cell(ax, c, t, OK if hit else BAD, title_color=OK if hit else INK, fs=6.6, frame_lw=1.6,
                     bg=OK_BG if hit else "#FFFFFF")
    # column headers: a shaded tab over the target column, a rule over the candidate columns
    top, first, last = (head[j].get_position() for j in (0, 1, 5))
    y = 1 - 0.13 / (rh * n + 0.30)
    fig.text((top.x0 + top.x1) / 2, y, "TARGET", ha="center", va="center", fontsize=7.4, fontweight="bold",
             color="white", bbox=dict(boxstyle="round,pad=0.25", fc=TGT_EDGE, ec="none"))
    fig.text((first.x0 + last.x1) / 2, y, "TOP-5 DISTINCT CANDIDATES (beam order)", ha="center", va="center",
             fontsize=7.4, fontweight="bold", color=INK)
    fig.add_artist(plt.Line2D([first.x0, last.x1], [y - 0.012, y - 0.012], transform=fig.transFigure,
                              color=INK, lw=0.8))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300)
    plt.close(fig)


def _spectrum(ax, wn, y, a, T, P, cmap, last, label, ticklabels=True):
    edges = wn[:T * P].reshape(T, P)
    an = (a - a.min()) / max(a.max() - a.min(), 1e-12)
    for t in range(T):
        ax.axvspan(edges[t, 0], edges[t, -1], color=cmap(0.85 * an[t]), lw=0, zorder=0)
    ax.plot(wn[:T * P], y, color=INK, lw=0.75, zorder=2)
    ax.set_xlim(max(wn[0], wn[T * P - 1]), min(wn[0], wn[T * P - 1]))
    ax.set_yticks([])
    ax.set_ylabel(label, fontsize=6.8, fontweight="bold")
    ax.tick_params(labelsize=6.6, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if last:
        ax.set_xlabel("wavenumber (cm$^{-1}$)", fontsize=7.2, fontweight="bold")
    if not ticklabels:
        ax.set_xticklabels([])


def _strip(ax, wn, v, T, P, cmap, label, ticks=False):
    edges = wn[:T * P].reshape(T, P)
    vn = (v - v.min()) / max(v.max() - v.min(), 1e-12)
    for t in range(T):
        ax.axvspan(edges[t, 0], edges[t, -1], color=cmap(0.9 * vn[t]), lw=0)
    ax.set_xlim(max(wn[0], wn[T * P - 1]), min(wn[0], wn[T * P - 1]))
    ax.set_yticks([])
    if not ticks:
        ax.set_xticks([])
    else:
        ax.tick_params(labelsize=6.6, length=2)
    ax.text(-0.005, 0.5, label, transform=ax.transAxes, ha="right", va="center", fontsize=6.4, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)


def fig_attention(tab, picks, spec, wn, T, P, A, O, path, with_occlusion=False):
    n = len(picks)
    hr = [3.0, 0.34, 0.34, 0.75] if with_occlusion else [3.0, 0.35]
    fig = plt.figure(figsize=(7.09, (2.05 if with_occlusion else 1.75) * n))
    outer = fig.add_gridspec(n, 2, width_ratios=[3.3, 2.0], hspace=0.38, wspace=0.06,
                             left=0.07 if with_occlusion else 0.04, right=0.995, top=0.96, bottom=0.07)
    for r, (label, i) in enumerate(picks):
        row = tab.loc[i]
        g = outer[r, 0].subgridspec(len(hr), 1, height_ratios=hr, hspace=0.05)
        ax = fig.add_subplot(g[0])
        _spectrum(ax, wn, spec[i].numpy()[:T * P], A[i], T, P, ATT, last=not with_occlusion and r == n - 1, label="",
                  ticklabels=not with_occlusion)
        ax.set_title(label, fontsize=7.8, loc="left", fontweight="bold", pad=2)
        if with_occlusion:
            _strip(fig.add_subplot(g[1]), wn, A[i], T, P, ATT, "attention")
            _strip(fig.add_subplot(g[2]), wn, np.clip(O[i], 0, None), T, P, OCC, "occlusion", ticks=True)
            if r == n - 1:
                ax2 = fig.add_subplot(g[3]); ax2.axis("off")
                ax2.text(0.5, -0.9, "wavenumber (cm$^{-1}$)", ha="center", va="top", fontsize=7.2,
                         fontweight="bold", transform=ax2.transAxes)
        gm = outer[r, 1].subgridspec(1, 2, wspace=0.08)
        mol_cell(fig.add_subplot(gm[0]), row["target"], f"target ({mw(row['target']):.0f} Da)", TGT_EDGE, fs=6.8,
                 frame_lw=1.6, bg=TGT_BG, title_color=TGT_EDGE)
        cand = row["cands"][0]
        hit = row["hit"] == 1
        d = mw(cand) - mw(row["target"])
        title = "#1 ✓" if hit else f"#1  T={row['sim1']:.2f}" + (f", {d:+.0f} Da" if abs(d) > 0.5 else "")
        axc = fig.add_subplot(gm[1])
        mol_cell(axc, cand, title, OK if hit else BAD, title_color=OK if hit else INK, fs=6.8, frame_lw=1.6,
                 bg=OK_BG if hit else "#FFFFFF")
        if not hit:
            axc.text(0.5, -0.05, f"target at #{int(row['hit'])}" if row["hit"] else "target not in top 10",
                     transform=axc.transAxes, ha="center", va="top", fontsize=6.4, color=MUTED, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300)
    plt.close(fig)


def fig_diagnostics(d, prior, wn, T, P, path):
    centers = wn[:T * P].reshape(T, P).mean(1)
    fig, axs = plt.subplots(1, 3, figsize=(7.09, 2.0), gridspec_kw=dict(width_ratios=[1.5, 1.2, 1.0]))
    axs[0].bar(centers, prior / prior.sum(), width=abs(centers[1] - centers[0]) * 0.9, color="#E08A2E")
    axs[0].axhline(1 / T, color=MUTED, lw=0.6, ls="--")
    axs[0].set_xlim(max(centers) + 80, min(centers) - 80)
    axs[0].set_xlabel("wavenumber (cm$^{-1}$)", fontsize=7)
    axs[0].set_ylabel("mean attention share", fontsize=7)
    axs[0].set_title("(a) test-set mean attention", fontsize=7.6, loc="left", fontweight="bold")
    keys = [("attention_vs_mean_profile", "attn vs mean profile"), ("attention_vs_intensity", "attn vs intensity"),
            ("occlusion_vs_intensity", "occl vs intensity"), ("attention_vs_occlusion", "attn vs occlusion")]
    axs[1].boxplot([d[k] for k, _ in keys], vert=False, widths=0.55, showfliers=False,
                   medianprops=dict(color=INK), patch_artist=True,
                   boxprops=dict(facecolor="#F6D7B0", edgecolor=INK, lw=0.6))
    axs[1].set_yticks(range(1, 5), [l for _, l in keys], fontsize=6.4)
    axs[1].axvline(0, color=MUTED, lw=0.6, ls="--")
    axs[1].set_xlabel("Spearman ρ per spectrum", fontsize=7)
    axs[1].set_title("(b) what attention tracks", fontsize=7.6, loc="left", fontweight="bold")
    ov = d["attention_top3_overlap_occlusion"]
    vals = [0, 1 / 3, 2 / 3, 1]
    axs[2].bar(np.arange(4) - 0.18, [(np.isclose(ov, v)).mean() for v in vals], 0.36, color="#E08A2E",
               label="observed")
    axs[2].bar(np.arange(4) + 0.18, [(np.isclose(d["chance_top3_overlap"], v)).mean() for v in vals], 0.36,
               color=FRAME, label="chance")
    axs[2].set_xticks(range(4), ["0", "1", "2", "3"])
    axs[2].set_xlabel("shared top-3 patches", fontsize=7)
    axs[2].set_ylabel("fraction of spectra", fontsize=7)
    axs[2].legend(fontsize=6, frameon=False)
    axs[2].set_title("(c) top-3 patch agreement", fontsize=7.6, loc="left", fontweight="bold")
    for ax in axs:
        ax.tick_params(labelsize=6.4)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout(w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="cv8c2zxy", help="W&B run id of the NIST fine-tune (default: full_cw01 seed 1)")
    p.add_argument("--out", default=os.path.join(REPO, "results", "pred_figures"))
    p.add_argument("--pod", default=None, help="Ray worker pod for kubectl cp (default: first *worker* pod)")
    p.add_argument("--remote-root", default="/app/data/outputs")
    p.add_argument("--beam10", default=None, help="true beam-10 candidates (rerank_candidates.py output); default "
                   "results/rerank_tta/beam10/cands_<run>.parquet. Without it the cluster's beam-50 predictions are "
                   "truncated to their first 10 beams (a proxy).")
    p.add_argument("--app-root", default=os.path.expanduser("~/.cache/matformer/app"))
    p.add_argument("--split", default="nist_random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--min-unique", type=int, default=1,
                   help="only pick Figure-4 rows with at least this many distinct candidates (5 = full rows; "
                        "biases picks toward uncertain spectra, since only ~1/3 of test spectra reach 5)")
    p.add_argument("--top5-targets", nargs="*", default=None, help="SMILES of targets to show (overrides picking)")
    p.add_argument("--attention-targets", nargs=3, default=None, help="3 target SMILES: correct, near miss, failure")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    try:
        os.nice(10)
    except OSError:
        pass

    pred_path = os.path.join(a.out, "inputs", f"{a.run}_test_predictions.parquet")
    ckpt = os.path.join(CKPT_DIR, f"{a.run}.ckpt")
    need = [x for x in (pred_path, ckpt) if not os.path.exists(x)]
    if need:
        pod = a.pod or worker_pod()
        fetch(f"{a.remote_root}/predictions/{a.run}/test_predictions.parquet", pred_path, pod)
        fetch(f"{a.remote_root}/checkpoints/{a.run}/best-model.ckpt", ckpt, pod)

    m, dm, spec, tgt, wn, P = load(a.app_root, a.split, ckpt)
    T = spec.shape[1] // P
    b10 = a.beam10 or os.path.join(REPO, "results", "rerank_tta", "beam10", f"cands_{a.run}.parquet")
    if os.path.exists(b10):
        c = pd.read_parquet(b10)
        c = c[c.split == "test"].sort_values(["mol", "beam"])
        pred = c.groupby("mol").agg(target=("target", "first"), preds=("smiles", list)).reset_index(drop=True)
        source = f"true beam-10 decode ({os.path.relpath(b10, REPO)})"
    else:
        pred = pd.read_parquet(pred_path)
        pred["preds"] = pred["preds"].map(lambda x: list(x)[:10])
        source = "cluster beam-50 predictions truncated to 10 beams (proxy)"
    print("candidates:", source, flush=True)
    dec = [s.replace(" ", "") for s in dm.tokenizer.batch_decode(tgt, skip_special_tokens=True)]
    key = lambda s: Chem.MolToInchiKey(mol(s)) if mol(s) is not None else s
    pos = {key(t): i for i, t in enumerate(pred["target"])}
    pred = pred.iloc[[pos[key(s)] for s in dec]].reset_index(drop=True)
    tab = outcome_table(pred)
    info = dict(run=a.run, candidates=source, n=len(tab),
                distinct_candidates_per_spectrum=dict(mean=float(tab.cands.map(len).mean()),
                                                      frac_ge5=float((tab.cands.map(len) >= 5).mean())), top1=float((tab.hit == 1).mean() * 100),
                top5=float(((tab.hit >= 1) & (tab.hit <= 5)).mean() * 100), top10=float((tab.hit > 0).mean() * 100),
                definitions=__doc__.split("Definitions")[1].split("    .venv")[0].strip())
    print(f"{a.run}: n={info['n']} top1={info['top1']:.1f} top5={info['top5']:.1f} top10={info['top10']:.1f}",
          flush=True)

    rng = np.random.default_rng(a.seed)
    tidx = {key(t): i for i, t in enumerate(tab["target"])}

    def pick(mask, k):
        idx = tab.index[mask].to_numpy()
        return [int(x) for x in rng.choice(idx, size=min(k, len(idx)), replace=False)]

    # ---- figure 4: top-5
    five = tab.cands.map(len) >= a.min_unique
    if a.top5_targets:
        top5 = [tidx[key(s)] for s in a.top5_targets]
        lab5 = [("correct @1" if tab.hit[i] == 1 else f"correct @{tab.hit[i]}" if tab.hit[i] else
                 ("near miss" if tab.sim1[i] >= 0.6 else "failure")) for i in top5]
    else:
        # one row per outcome drawn without a filter, plus one correct@1 and one correct@2–5 row drawn from
        # spectra whose beam held >= 5 distinct molecules, to show what a full candidate list looks like
        rich = tab.cands.map(len) >= 5
        groups = [("correct @1", (tab.hit == 1) & five, 1), ("correct @1", (tab.hit == 1) & rich, 1),
                  ("correct @2–5", (tab.hit >= 2) & (tab.hit <= 5) & five, 1),
                  ("correct @2–5", (tab.hit >= 2) & (tab.hit <= 5) & rich, 1),
                  ("near miss", (tab.hit == 0) & (tab.sim1 >= 0.6) & five, 1),
                  ("failure", (tab.hit == 0) & (tab.sim1 < 0.3) & five, 1)]
        top5, lab5 = [], []
        for lab, msk, k in groups:
            got = pick(msk & ~tab.index.isin(top5), k)
            top5 += got
            lab5 += [lab] * len(got)
    fig_top5(tab, top5, lab5, os.path.join(a.out, "fig_mol_preds_top5"))
    if not a.top5_targets and a.min_unique < 5:     # comparison variant restricted to full rows
        full = tab.cands.map(len) >= 5
        rf, lf = [], []
        for lab, msk, k in [("correct @1", (tab.hit == 1), 2), ("correct @2–5", (tab.hit >= 2) & (tab.hit <= 5), 2),
                            ("near miss", (tab.hit == 0) & (tab.sim1 >= 0.6), 1),
                            ("failure", (tab.hit == 0) & (tab.sim1 < 0.3), 1)]:
            got = pick(msk & full, k)
            rf += got
            lf += [lab] * len(got)
        fig_top5(tab, rf, lf, os.path.join(a.out, "fig_mol_preds_top5_fullrows"))
        info["top5_fullrows_examples"] = [dict(row=l, target=tab.target[i], hit_rank=int(tab.hit[i]))
                                          for i, l in zip(rf, lf)]

    # ---- per-patch quantities over the whole test set
    print("attention + occlusion over the test set ...", flush=True)
    top1 = [c[0] if len(c) else "C" for c in tab.cands]
    A, O, I = per_patch(m, dm, spec, top1, T, P)
    np.savez_compressed(os.path.join(a.out, "per_patch.npz"), attention=A, occlusion=O, intensity=I,
                        hit=tab.hit.to_numpy(), target=tab.target.to_numpy().astype(str),
                        top1=np.array(top1, dtype=str), wavenumbers=wn, patch=P)
    d, prior = diagnostics(A, O, I)
    fig_diagnostics(d, prior, wn, T, P, os.path.join(a.out, "fig_attention_diagnostics"))

    # ---- figure 3: attention examples
    if a.attention_targets:
        att_idx = [tidx[key(s)] for s in a.attention_targets]
    else:
        # own generator, so that changing the Figure-4 selection does not reshuffle these examples
        ra = np.random.default_rng(a.seed + 1)
        pk = lambda msk: int(ra.choice(tab.index[msk].to_numpy()))
        att_idx = [pk(tab.hit == 1), pk((tab.hit != 1) & (tab.sim1 >= 0.5) & (tab.sim1 < 0.99)), pk((tab.hit == 0) & (tab.sim1 < 0.3))]
    att = list(zip(["(a) correct at rank 1", "(b) near miss", "(c) failure"], att_idx))
    fig_attention(tab, att, spec, wn, T, P, A, O, os.path.join(a.out, "fig_mol_preds_attention"))
    fig_attention(tab, att, spec, wn, T, P, A, O, os.path.join(a.out, "fig_mol_preds_attention_occlusion"),
                  with_occlusion=True)

    summ = lambda v: dict(median=round(float(np.median(v)), 3), q25=round(float(np.quantile(v, 0.25)), 3),
                          q75=round(float(np.quantile(v, 0.75)), 3), mean=round(float(np.mean(v)), 3))
    info["attention_diagnostics"] = {k: summ(v) for k, v in d.items()}
    info["attention_mean_profile"] = [round(float(x), 4) for x in prior / prior.sum()]
    by_hit = lambda v: dict(correct=summ(v[tab.hit == 1]), wrong=summ(v[tab.hit != 1]))
    info["attention_vs_occlusion_by_outcome"] = by_hit(d["attention_vs_occlusion"])
    info["top5_examples"] = [dict(row=l, target=tab.target[i], cands=list(tab.cands[i][:5]), hit_rank=int(tab.hit[i]),
                                  sim1=round(float(tab.sim1[i]), 3)) for i, l in zip(top5, lab5)]
    info["attention_examples"] = [dict(panel=l, target=tab.target[i], top1=tab.cands[i][0], hit_rank=int(tab.hit[i]),
                                       sim1=round(float(tab.sim1[i]), 3),
                                       attention_vs_occlusion=round(float(d["attention_vs_occlusion"][i]), 3))
                                  for l, i in att]
    json.dump(info, open(os.path.join(a.out, "examples.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in info.items() if k != "definitions"}, indent=1, default=float))


if __name__ == "__main__":
    main()
