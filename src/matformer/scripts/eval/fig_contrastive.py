"""Contrastive alignment figures for the revised paper: fig_contrastive (panels a-c, main text, fig:retrieval)
and fig_contrastive_umap (the UMAP, for the ESI if used).

Panels:
  (a) R@K, spectrum -> SMILES retrieval over the 388 distinct NIST test molecules, K = 1..10, for both contrastive
      weights (lambda = 0.1 headline, lambda = 1), mean over 3 seeds with the seed range
  (b) cosine similarity of spectrum-molecule pairs: each spectrum with its own molecule, and with the other molecules
      binned by their Tanimoto similarity to its own (is the space chemically organised?)
  (c) among spectra whose beam-10 candidates include the target and number >= 2: is the target ranked first by the
      beam score, by the contrastive similarity, by both or by neither (the two criteria are complementary, which is
      why re-ranking with both helps)
  UMAP (separate figure): the headline model's spectrum and SMILES embeddings, coloured by compound class; thin lines join each
      spectrum to its own molecule

Embeddings are computed on CPU from the checkpoints in ~/.cache/matformer/checkpoints and cached in --out
(embeddings_<run>.npz); candidates come from the beam-10 decode in results/rerank_tta/beam10/cands_<run>.parquet.

    .venv/bin/python -m matformer.scripts.eval.fig_contrastive
"""
import argparse
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": 0.6})
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
CKPT_DIR = os.path.expanduser("~/.cache/matformer/checkpoints")
INK, MUTED, GRID = "#222222", "#6F6F6F", "#E6E6E6"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # fixed order
RUNS = {"λ = 0.1": ["cv8c2zxy", "5tvy6f72", "hg4iceg0"], "λ = 1": ["4gl8zrxh", "xmikgwc0", "l7wmflat"]}
LAM_COLOR = {"λ = 0.1": SERIES[0], "λ = 1": SERIES[1]}
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
# one class per molecule, first match wins; order = colour slot
CLASSES = [("carbonyl", "[CX3]=[OX1]"), ("alcohol / phenol", "[OX2H1][#6]"), ("other N", "[#7]"),
           ("S-containing", "[#16]"), ("halogenated", "[F,Cl,Br,I]"), ("ether / other O", "[#8]"),
           ("aromatic hydrocarbon", "a"), ("aliphatic hydrocarbon", "*")]


# ---------------------------------------------------------------- data
@torch.no_grad()
def embed_run(run, app_root, split):
    from matformer.scripts.eval.paper_figures import embeddings, load
    m, dm, spec, tgt, _, _ = load(app_root, split, os.path.join(CKPT_DIR, f"{run}.ckpt"))
    S, M = embeddings(m, spec, tgt)
    smi = [s.replace(" ", "") for s in dm.tokenizer.batch_decode(tgt, skip_special_tokens=True)]
    S = S / np.linalg.norm(S, axis=1, keepdims=True)
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    return S, M, np.array(smi)


def get_embeddings(run, out, app_root, split):
    path = os.path.join(out, f"embeddings_{run}.npz")
    if not os.path.exists(path):
        print(f"embedding {run} ...", flush=True)
        S, M, smi = embed_run(run, app_root, split)
        np.savez_compressed(path, S=S, M=M, smiles=smi)
    z = np.load(path)
    return z["S"], z["M"], z["smiles"]


def recall_at(S, M, ks):
    A = S @ M.T
    rank = (A >= np.diag(A)[:, None]).sum(1)          # ties count against the query (rank >= 1)
    return np.array([(rank <= k).mean() * 100 for k in ks]), rank


def fps(smiles):
    return [GEN.GetFingerprint(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) is not None else None for s in smiles]


def compound_class(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return len(CLASSES) - 1
    for k, (_, sm) in enumerate(CLASSES[:-1]):
        if m.HasSubstructMatch(Chem.MolFromSmarts(sm)):
            return k
    return len(CLASSES) - 1


def distinct_candidates(cands_path):
    c = pd.read_parquet(cands_path)
    c = c[c.split == "test"].sort_values(["mol", "beam"])
    c = c[c.key.notna()].drop_duplicates(["mol", "key"], keep="first")
    c["correct"] = c.key == c.target_key
    c["rank"] = c.groupby("mol").cumcount() + 1
    return c


def selection_counts(c):
    """Among spectra whose distinct candidates include the target and number >= 2: who picks it?"""
    rows = []
    for _, g in c.groupby("mol"):
        if len(g) < 2 or not g.correct.any():
            continue
        beam1 = bool(g.correct.iloc[0])
        coca1 = bool(g.loc[g.coca.idxmax(), "correct"])
        rows.append((beam1, coca1))
    r = np.array(rows, dtype=bool)
    return dict(n=int(len(r)), beam_only=int((r[:, 0] & ~r[:, 1]).sum()), coca_only=int((~r[:, 0] & r[:, 1]).sum()),
                both=int((r[:, 0] & r[:, 1]).sum()), neither=int((~r[:, 0] & ~r[:, 1]).sum()))


# ---------------------------------------------------------------- figure
def style(ax, grid_y=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#9A9A9A")
    ax.spines["bottom"].set_color("#9A9A9A")
    ax.tick_params(labelsize=6.4, length=2, color="#9A9A9A")
    if grid_y:
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def title(ax, s):
    ax.set_title(s, fontsize=7.4, loc="left", fontweight="bold", pad=3)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(REPO, "results", "contrastive"))
    p.add_argument("--app-root", default=os.path.expanduser("~/.cache/matformer/app"))
    p.add_argument("--split", default="nist_random")
    p.add_argument("--headline", default="cv8c2zxy")
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    try:
        os.nice(10)
    except OSError:
        pass

    ks = np.arange(1, 11)
    rk, info = {}, dict(gallery=None, recall={}, cosine={}, selection={})
    for lam, runs in RUNS.items():
        R = []
        for run in runs:
            S, M, smi = get_embeddings(run, a.out, a.app_root, a.split)
            r, _ = recall_at(S, M, ks)
            R.append(r)
            A = S @ M.T
            info["cosine"][run] = dict(matched_mean=float(np.diag(A).mean()), matched_sd=float(np.diag(A).std()),
                                       unmatched_mean=float(A[~np.eye(len(A), dtype=bool)].mean()),
                                       unmatched_sd=float(A[~np.eye(len(A), dtype=bool)].std()))
        rk[lam] = np.array(R)
        info["gallery"] = int(len(S))
        info["recall"][lam] = {f"R@{k}": dict(mean=float(rk[lam][:, k - 1].mean()), min=float(rk[lam][:, k - 1].min()),
                                              max=float(rk[lam][:, k - 1].max()),
                                              per_seed=[float(x) for x in rk[lam][:, k - 1]]) for k in (1, 5, 10)}
        for run in runs:
            cp = os.path.join(REPO, "results", "rerank_tta", "beam10", f"cands_{run}.parquet")
            if os.path.exists(cp):
                info["selection"][run] = selection_counts(distinct_candidates(cp))

    # headline model: embeddings, classes, structural similarity
    S, M, smi = get_embeddings(a.headline, a.out, a.app_root, a.split)
    n = len(S)
    A = S @ M.T
    F = fps(smi)
    T = np.array([DataStructs.BulkTanimotoSimilarity(f, F) for f in F])
    cls = np.array([compound_class(s) for s in smi])
    info["class_counts"] = {CLASSES[k][0]: int((cls == k).sum()) for k in range(len(CLASSES))}
    off = ~np.eye(n, dtype=bool)
    bins = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0001])
    tb = np.digitize(T[off], bins) - 1
    cos_off = A[off]
    groups = [cos_off[tb == b] for b in range(len(bins) - 1)]
    info["cosine_vs_tanimoto"] = [dict(bin=f"{bins[b]:.1f}–{min(bins[b + 1], 1):.1f}", n=int(len(g)),
                                       median=float(np.median(g)) if len(g) else None) for b, g in enumerate(groups)]
    import umap
    emb = umap.UMAP(n_neighbors=15, min_dist=0.25, metric="cosine", random_state=0).fit_transform(np.vstack([S, M]))
    cands = distinct_candidates(os.path.join(REPO, "results", "rerank_tta", "beam10", f"cands_{a.headline}.parquet"))
    tfp = {}
    tani = []
    for _, r in cands.iterrows():
        if r.target not in tfp:
            m_ = Chem.MolFromSmiles(r.target)
            tfp[r.target] = GEN.GetFingerprint(m_) if m_ is not None else None
        m_ = Chem.MolFromSmiles(r.smiles)
        tani.append(DataStructs.TanimotoSimilarity(tfp[r.target], GEN.GetFingerprint(m_))
                    if m_ is not None and tfp[r.target] is not None else 0.0)
    cands["tanimoto"] = tani
    from scipy.stats import spearmanr
    multi = cands.groupby("mol").filter(lambda g: len(g) >= 3)
    rhos = [spearmanr(g.tanimoto, g.coca).statistic for _, g in multi.groupby("mol")
            if g.tanimoto.nunique() > 1 and g.coca.nunique() > 1]
    info["candidates"] = dict(n_candidates=int(len(cands)), n_spectra=int(cands.mol.nunique()),
                              spearman_coca_tanimoto_within_spectrum_median=float(np.nanmedian(rhos)),
                              n_spectra_for_spearman=int(len(rhos)))

    # ------------------------------------------------------------ figure 1: (a)-(c), main text
    fig = plt.figure(figsize=(7.09, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], wspace=0.48, left=0.07, right=0.985, top=0.88,
                          bottom=0.2)

    # (a) R@K
    ax = fig.add_subplot(gs[0, 0])
    for lam, R in rk.items():
        col = LAM_COLOR[lam]
        ax.fill_between(ks, R.min(0), R.max(0), color=col, alpha=0.18, lw=0)
        ax.plot(ks, R.mean(0), color=col, lw=1.4, marker="o", ms=3.2, mec="white", mew=0.6,
                label=f"{lam} (R@1 {R[:, 0].mean():.1f}%)")
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    lo = min(R.min() for R in rk.values())
    ax.set_ylim(max(0, np.floor(lo / 5) * 5 - 1), 100.5)
    ax.set_xlabel("K", fontsize=6.8)
    ax.set_ylabel("R@K (%)", fontsize=6.8)
    style(ax)
    ax.legend(fontsize=6.0, frameon=False, loc="lower right", handlelength=1.6, borderaxespad=0.2)
    title(ax, f"(a) retrieval among {n} molecules")

    # (b) cosine vs Tanimoto
    ax = fig.add_subplot(gs[0, 1])
    pos = np.arange(len(groups))
    vp = ax.boxplot([g for g in groups] + [np.diag(A)], positions=list(pos) + [len(groups) + 0.6], widths=0.6,
                    showfliers=False, patch_artist=True, medianprops=dict(color=INK, lw=0.9),
                    whiskerprops=dict(color="#8A8A8A", lw=0.6), capprops=dict(color="#8A8A8A", lw=0.6),
                    boxprops=dict(lw=0.6, color="#8A8A8A"))
    for k, b in enumerate(vp["boxes"]):
        b.set_facecolor("#CDE2FB" if k < len(groups) else SERIES[0])
    ax.set_xticks(list(pos) + [len(groups) + 0.6],
                  [f"{bins[b]:.1f}" for b in range(len(groups))] + ["own"], fontsize=6.0)
    ax.set_xlabel("Tanimoto to the spectrum's own molecule", fontsize=6.8)
    ax.set_ylabel("cosine (spectrum, molecule)", fontsize=6.8)
    style(ax)
    title(ax, "(b) similarity follows structure")

    # (c) which criterion ranks the correct candidate first
    ax = fig.add_subplot(gs[0, 2])
    sel = info["selection"][a.headline]
    labels = ["both", "beam only", "similarity only", "neither"]
    vals = [sel["both"], sel["beam_only"], sel["coca_only"], sel["neither"]]
    cols = ["#7F7F7F", "#BDBDBD", SERIES[0], "#E3E3E3"]
    ax.barh(range(4), vals, color=cols, height=0.64)
    for y, v in enumerate(vals):
        ax.text(v + max(vals) * 0.02, y, f"{v}", va="center", fontsize=6.2, color=INK)
    ax.set_yticks(range(4), labels, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel(f"spectra (n = {sel['n']})", fontsize=6.8)
    style(ax, grid_y=False)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    title(ax, "(c) target ranked first by")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_contrastive.{ext}"), dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------ figure 2: UMAP (ESI or omit)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01)
    for i in range(n):
        ax.plot([emb[i, 0], emb[n + i, 0]], [emb[i, 1], emb[n + i, 1]], color="#D4D4D4", lw=0.3, zorder=0)
    handles = []
    for k, (name, _) in enumerate(CLASSES):
        sel_ = cls == k
        ax.scatter(emb[:n][sel_, 0], emb[:n][sel_, 1], s=10, color=SERIES[k], lw=0.3, ec="white", zorder=2)
        ax.scatter(emb[n:][sel_, 0], emb[n:][sel_, 1], s=10, facecolor="white", ec=SERIES[k], lw=0.7, zorder=1)
        handles.append(plt.Line2D([], [], ls="", marker="o", ms=4.2, color=SERIES[k], label=f"{name} ({sel_.sum()})"))
    handles += [plt.Line2D([], [], ls="", marker="o", ms=4.2, color="#555555", label="spectrum"),
                plt.Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec="#555555", label="its molecule")]
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(False)
    x0, x1 = emb[:, 0].min(), emb[:, 0].max()
    ax.set_xlim(x0 - 0.02 * (x1 - x0), x1 + 0.75 * (x1 - x0))      # room for the legend on the right
    ax.legend(handles=handles, fontsize=6.2, frameon=False, loc="upper right", handletextpad=0.1,
              borderaxespad=0.0, labelspacing=0.6, title="compound class (n)", title_fontsize=6.4,
              alignment="left")
    title(ax, "Shared embedding space, UMAP (λ = 0.1, seed 1)")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_contrastive_umap.{ext}"), dpi=300)
    plt.close(fig)

    json.dump(info, open(os.path.join(a.out, "contrastive.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
