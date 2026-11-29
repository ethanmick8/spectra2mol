"""ESI figures and table values for the revision (2026-11-25), from saved predictions, checkpoints and the queue state.

Writes into --out (default results/esi/):
  nn_similarity.{pdf,png}          Fig. S-nn: Tanimoto of each NIST test molecule to its nearest training molecule,
                                   random vs scaffold split
  fusion_measures.{pdf,png}        Fig. S-fusion: learned 2-additive measures of the lambda = 1 full model (3 seeds):
                                   Shapley per layer, interaction matrix, test-time knock-outs
  gallery_random30_p{1,2,3}.{pdf,png}  Fig. S-gallery: 30 random NIST test spectra (seed 0), headline model seed 1,
                                   distinct valid candidates of the beam-10 decode
  esi_values.json                  every number the ESI tables quote from this script (identity, beam, formula,
                                   similarity, budget, scaffold, gallery counts, fusion measures)

    .venv/bin/python -m matformer.scripts.eval.esi_assets
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from matformer.evaluation.metrics import aggregate, per_sample_table
from matformer.scripts.eval.fig_predictions import FRAME, INK, MUTED, OK, OK_BG, TGT_BG, TGT_EDGE, mol_cell
from matformer.scripts.eval.paper_figures import mw, tanimoto

RDLogger.DisableLog("rdApp.*")
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.linewidth": 0.6})
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
STATS = os.path.expanduser("~/research/revision/stats")
CKPT = os.path.expanduser("~/.cache/matformer/checkpoints")
HEAD = ["cv8c2zxy", "5tvy6f72", "hg4iceg0"]
LAM1 = ["4gl8zrxh", "xmikgwc0", "l7wmflat"]
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
AX = "#9A9A9A"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AX)
    ax.tick_params(labelsize=6.6, length=2, color=AX)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


def preds_beam10(run):
    return pd.read_parquet(f"{REPO}/results/fragments/inputs/{run}/test_predictions.parquet").sort_values("index")


def table_from(pred, top=None):
    return per_sample_table(pred["target"].tolist(), [list(p)[:top] if top else list(p) for p in pred["preds"]])


# ------------------------------------------------------------------------------------------------ figures
def fig_nn_similarity(out):
    res = {}
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    for (name, path), col in zip([("random", "nist_random.csv"), ("scaffold", "nist_scaffold.csv")], SERIES):
        s = pd.read_csv(f"{REPO}/splits/{path}")
        s = s[s.split.isin(["train", "test"])]
        fps = {r.Index: GEN.GetFingerprint(Chem.MolFromSmiles(r.smiles)) for r in s.itertuples()
               if Chem.MolFromSmiles(r.smiles) is not None}
        tr = [fps[i] for i in s.index[s.split == "train"] if i in fps]
        te = [fps[i] for i in s.index[s.split == "test"] if i in fps]
        nn = np.array([max(DataStructs.BulkTanimotoSimilarity(f, tr)) for f in te])
        res[name] = dict(n_test=int(len(te)), n_train=int(len(tr)), median=float(np.median(nn)),
                         frac_ge_0_8=float((nn >= 0.8).mean()))
        ax.hist(nn, bins=np.linspace(0, 1, 41), histtype="stepfilled", alpha=0.35, color=col, lw=0)
        ax.hist(nn, bins=np.linspace(0, 1, 41), histtype="step", color=col, lw=1.0,
                label=f"{name} split (n = {len(te)})")
        ax.axvline(np.median(nn), color=col, ls="--", lw=0.9)
    ax.set_xlabel("Tanimoto similarity to the nearest training molecule", fontsize=7)
    ax.set_ylabel("test molecules", fontsize=7)
    ax.legend(fontsize=6.4, frameon=False)
    style(ax)
    fig.tight_layout()
    save(fig, out, "nn_similarity")
    return res


def choquet_from_ckpt(run):
    sd = torch.load(f"{CKPT}/{run}.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    rv, rw = sd["encoder_fusion.aggregator.raw_v"].float(), sd["encoder_fusion.aggregator.raw_w"].float()
    G, K = rv.shape
    mask = 1.0 - torch.eye(K).unsqueeze(0)
    W = rw * mask
    W = (W + W.transpose(1, 2)) / 2
    iu = torch.triu_indices(K, K, offset=1)
    pairs = W[:, iu[0], iu[1]]
    v = F.softplus(rv) + F.relu(-W).sum(2)
    Z = v.sum(1) + pairs.sum(1)
    v, W = (v / Z[:, None]).numpy(), (W / Z[:, None, None]).numpy()
    return v, W, v + 0.5 * W.sum(-1)          # singletons [G,K], pairs [G,K,K], Shapley [G,K]


def fig_fusion_measures(out):
    meas = {r: choquet_from_ckpt(r) for r in LAM1}
    ko = pd.read_csv(os.path.expanduser("~/research/revision/model_internals_v2/knockouts.csv"))
    fig = plt.figure(figsize=(7.09, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 0.85, 1.05], wspace=0.75, left=0.07, right=0.985, top=0.86,
                          bottom=0.2)
    # (a) Shapley per layer
    ax = fig.add_subplot(gs[0])
    L = np.arange(1, 7)
    for i, (r, (v, W, phi)) in enumerate(meas.items()):
        x = L + (i - 1) * 0.22
        ax.bar(x, phi.mean(0), width=0.2, color=SERIES[i], label=f"seed {i + 1}", zorder=2)
        ax.scatter(np.repeat(x, phi.shape[0]), phi.T.ravel(), s=2.5, color=INK, alpha=0.45, lw=0, zorder=3)
    ax.axhline(1 / 6, color=MUTED, lw=0.6, ls="--")
    ax.set_xticks(L, [f"L{i}" for i in L])
    ax.set_ylabel("Shapley value $\\phi_\\ell$", fontsize=7)
    ax.legend(fontsize=5.8, frameon=False, handlelength=1)
    style(ax)
    ax.set_title("(a) layer weights", fontsize=7.4, loc="left", fontweight="bold")
    # (b) interactions (mean over groups and seeds)
    ax = fig.add_subplot(gs[1])
    Wm = np.mean([W.mean(0) for v, W, phi in meas.values()], axis=0) * 1e6
    lim = np.abs(Wm).max()
    im = ax.imshow(np.where(np.triu(np.ones((6, 6)), 1) > 0, Wm, np.nan), cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_xticks(range(6), [f"L{i}" for i in L]); ax.set_yticks(range(6), [f"L{i}" for i in L])
    ax.tick_params(labelsize=6.2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=5.6)
    cb.set_label("$\\times 10^{-6}$", fontsize=6.2)
    ax.set_title("(b) interactions $I_{\\ell\\ell'}$", fontsize=7.4, loc="left", fontweight="bold", pad=6)
    # (c) knock-outs, token accuracy
    ax = fig.add_subplot(gs[2])
    conds = ["fusion: pair terms off", "fusion: drop L1", "fusion: drop L2", "fusion: drop L6",
             "fusion: uniform mean", "fusion: last layer only"]
    labels = ["pair terms removed", "drop layer 1", "drop layer 2", "drop layer 6", "uniform mean", "last layer only"]
    t = ko[ko.metric == "token_acc"]
    base = t[t.condition == "full model"].set_index("run").value
    for i, run in enumerate(sorted(t.run.unique())):
        d = t[t.run == run].set_index("condition")
        vals = [d.loc[c, "value"] * 100 for c in conds]
        ax.scatter(vals, np.arange(len(conds)) + (i - 1) * 0.18, s=9, color=SERIES[i], zorder=3,
                   label=f"seed {i + 1}")
        ax.axvline(base[run] * 100, color=SERIES[i], lw=0.5, ls=":")
    ax.set_yticks(range(len(conds)), labels, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlabel("teacher-forced token accuracy (%)", fontsize=7)
    style(ax)
    ax.grid(axis="x", color="#EEEEEE", lw=0.5)
    ax.set_title("(c) test-time knock-outs", fontsize=7.4, loc="left", fontweight="bold")
    save(fig, out, "fusion_measures")
    return {f"seed{i + 1}": dict(run=r, shapley=[round(float(x), 3) for x in phi.mean(0)],
                                 sum_abs_pairs_per_group=float(np.abs(np.triu(W, 1)).sum((1, 2)).mean()))
            for i, (r, (v, W, phi)) in enumerate(meas.items())}


def fig_gallery(out, run=HEAD[0], n=30, seed=0, per_page=10):
    pred = preds_beam10(run).reset_index(drop=True)
    from matformer.evaluation.metrics import evaluate_sample
    rows = []
    for t, p in zip(pred.target, pred.preds):
        ev = evaluate_sample(t, list(p))
        rows.append(dict(target=t, cands=ev.unique_smiles[:10], hit=ev.hit_rank() or 0))
    tab = pd.DataFrame(rows)
    pick = list(np.random.default_rng(seed).choice(len(tab), size=n, replace=False))
    g = tab.loc[pick]
    ncol = max(1, int(g.cands.map(len).max()))
    pages = [pick[i:i + per_page] for i in range(0, n, per_page)]
    for pnum, rows_ in enumerate(pages, 1):
        fig = plt.figure(figsize=(7.09, 0.82 * len(rows_) + 0.2))
        gs = fig.add_gridspec(len(rows_), ncol + 2, width_ratios=[1, 0.08] + [1] * ncol, wspace=0.06,
                              hspace=0.42, left=0.01, right=0.995, top=1 - 0.12 / (0.82 * len(rows_) + 0.2),
                              bottom=0.004)
        for r, i in enumerate(rows_):
            row = tab.loc[i]
            mol_cell(fig.add_subplot(gs[r, 0]), row.target, f"{mw(row.target):.0f} Da", TGT_EDGE, fs=5.4,
                     frame_lw=1.2, bg=TGT_BG, title_color=TGT_EDGE)
            for k in range(ncol):
                ax = fig.add_subplot(gs[r, k + 2])
                if k >= len(row.cands):
                    ax.axis("off")
                    continue
                c = row.cands[k]
                hit = row.hit == k + 1
                mol_cell(ax, c, f"#{k + 1} " + ("✓" if hit else f"T={tanimoto(row.target, c):.2f}"),
                         OK if hit else FRAME, fs=5.0, frame_lw=1.2 if hit else 0.6, bg=OK_BG if hit else "#FFFFFF",
                         title_color=OK if hit else INK)
        save(fig, out, f"gallery_random30_p{pnum}")
    return dict(run=run, seed=seed, pages=len(pages), rank1=int((g.hit == 1).sum()),
                within10=int((g.hit > 0).sum()), not_found=int((g.hit == 0).sum()),
                max_candidates=ncol, picks=[int(x) for x in pick])


# ------------------------------------------------------------------------------------------------ values
def values():
    v = {}
    # identity and beam table, headline model
    t10 = [table_from(preds_beam10(r)) for r in HEAD]
    m = lambda col, ts: float(np.mean([t[col].mean() * 100 for t in ts]))
    v["identity"] = {k: dict(nostereo=m(f"top{k}", t10), stereo=m(f"top{k}_stereo", t10)) for k in (1, 5, 10)}
    tk = pd.read_csv(f"{REPO}/splits/nist_random.csv").query("split == 'test'")
    std_keys = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in tk.smiles]
    v["identity"]["test_targets_with_stereo_or_isotope_layer"] = int(sum(k.split("-")[1] != "UHFFFAOYSA"
                                                                         for k in std_keys))
    b50 = []
    for r in HEAD:
        c = pd.read_parquet(f"{REPO}/results/rerank_tta/beam50/cands_{r}.parquet")
        c = c[c.split == "test"].sort_values(["mol", "beam"])
        p = c.groupby("mol").agg(target=("target", "first"), preds=("smiles", list)).reset_index()
        b50.append(table_from(p))
    v["beam"] = dict(
        beam10_raw={k: m(f"top{k}_raw", t10) for k in (1, 5, 10)},
        beam10_distinct={k: m(f"top{k}", t10) for k in (1, 5, 10)},
        beam10_distinct_per_spectrum=float(np.mean([t.n_unique_valid.mean() for t in t10])),
        beam50_distinct={k: m(f"top{k}", b50) for k in (1, 5, 10)},
        beam50_distinct_per_spectrum=float(np.mean([t.n_unique_valid.mean() for t in b50])),
        beam50_n_beams=int(b50[0].n_beams.max()))
    # similarity / composition (main tab:similarity, ESI tab:supp:formula): headline, formula, Alberts 2025 (3 seeds)
    def sim(tables):
        ag = [aggregate(t, n_boot=10) for t in tables]
        g = lambda k: float(np.mean([a[k] for a in ag]))
        return dict(top1=float(np.mean([a["top1"]["acc"] * 100 for a in ag])),
                    maccs=g("tanimoto_maccs_mean_all"), rdkit=g("tanimoto_rdkit_mean_all"),
                    morgan=g("tanimoto_morgan2_2048_mean_all"), mw_mae=g("mw_abs_err_mean_valid_top1"),
                    formula_acc=g("formula_match") * 100, n_seeds=len(ag))
    v["similarity"] = {
        "full_cw01": sim(t10),
        "full_formula_first10": sim([table_from(pd.read_parquet(os.path.expanduser(
            f"~/.cache/matformer/fragments/predictions/{r}/test_predictions.parquet")).sort_values("index"), 10)
            for r in ("qv8o9xjy", "zr95b4sz", "lg6xw99f")]),
        "alberts2025_their": sim([table_from(pd.read_parquet(f"{STATS}/basepred/mma_results_full_spec{x}_predictions-nist-b10.parquet"))
                                  for x in ("", "_s2", "_s3")]),
    }
    # scaffold: Alberts 2025 first-candidate similarity
    sc = f"{STATS}/basepred/mma_results_full_spec_predictions-nist_scaffold-b10.parquet"
    if os.path.exists(sc):
        v["scaffold_alberts2025"] = sim([table_from(pd.read_parquet(sc))])
    # training budget from the queue state
    st = json.load(open(f"{REPO}/kube/ray/queue/revision_state.json"))
    def conv(prefix):
        rs = []
        for s in (1, 2, 3):
            c = (st.get(f"{prefix}:s{s}") or {}).get("convergence") or ""
            d = dict(re.findall(r"(\w+)=([\d.]+)", c))
            if d:
                rs.append(dict(sel=float(d["best_epoch"]), stop=float(d["epochs_trained"]),
                               steps=float(d["global_steps"]) / 1e3, hours=float(d["fit_minutes"]) / 60))
        return {k: float(np.mean([r[k] for r in rs])) for k in ("sel", "stop", "steps", "hours")} | {"n": len(rs)} \
            if rs else None
    v["budget"] = {p: conv(p) for p in ("pre:full_cw01", "nist:full_cw01", "pre:nofusion_cw01", "nist:nofusion_cw01",
                                        "pre:nococa", "nist:nococa", "pre:full", "nist:full", "pre:dense_fusion",
                                        "nist:dense_fusion", "scratch:full", "nist_noaug:full", "pre:full_formula",
                                        "nist:full_formula")}
    return v


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(REPO, "results", "esi"))
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    info = dict(nn_similarity=fig_nn_similarity(a.out), fusion_measures=fig_fusion_measures(a.out),
                gallery=fig_gallery(a.out))
    info.update(values())
    json.dump(info, open(os.path.join(a.out, "esi_values.json"), "w"), indent=1)
    print(json.dumps(info, indent=1)[:6000])


if __name__ == "__main__":
    main()
