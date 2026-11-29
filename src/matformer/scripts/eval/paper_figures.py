"""Prediction figures for the revised paper, regenerated from one trained model (run R4, 2026-11-23).

Writes, from a checkpoint and its saved test predictions:

  fig_mol_preds_attention   three NIST test spectra (correct / near miss / failure) with the decoder's
                            cross-attention over spectral patches, averaged over heads, decoder layers
                            and the tokens of the model's own top-ranked candidate (teacher forcing)
  fig_mol_preds_top5        target and top-5 distinct valid candidates for six spectra chosen to show
                            outcomes (correct at rank 1, correct at rank 2-5, near miss, failure)
  fig_contrastive_results   CoCa retrieval: R@K, UMAP of spectrum and SMILES embeddings, matched vs
                            unmatched cosine similarity
  gallery_random30_p{1..3}  30 test spectra drawn uniformly at random (seed 0): target and all distinct
                            valid candidates (up to 10), with molecular weight and Tanimoto to the target
  examples.json             which molecules were chosen, and the numbers quoted in captions/text

Everything runs on CPU on this machine; nothing is written to W&B or the cluster.

    uv run python -m matformer.scripts.eval.paper_figures \\
        --ckpt ~/.cache/matformer/checkpoints/4gl8zrxh.ckpt \\
        --predictions ../revision/figures_v3/inputs/full_s1_b10_predictions.parquet \\
        --out ../revision/figures_v3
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
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator

from matformer.evaluation.metrics import evaluate_sample
from matformer.scripts.eval.fusion_report import CONF_DIR

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
OK, BAD, INK, MUTED = "#2a9d55", "#c0392b", "#222222", "#777777"


def load(app_root, split, ckpt):
    import matformer.main  # noqa: F401  registers resolvers
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from matformer.models.transformer_vit import SmilesViT
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "data=nist", f"paths.project_root={app_root}", "data.n_cpus=0", "data.augmentations=[]",
            "data.use_cache=false", f"data.split_manifest={app_root}/data/smiles_ir/splits/{split}.parquet"])
    dm = instantiate(cfg.data, data_ref=pd.read_parquet(cfg.data.data_path))
    dm.setup("test")
    ds = dm.test_dataloader().dataset
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0,
                                         collate_fn=dm.test_dataloader().collate_fn)
    spec = torch.cat([b[0] for b in loader])
    tgt = torch.cat([b[1] for b in loader])
    tok = {"_target_": "transformers.AutoTokenizer.from_pretrained",
           "pretrained_model_name_or_path": f"{app_root}/data/smiles_ir/ma_tokenizer"}
    m = SmilesViT.load_from_checkpoint(ckpt, map_location="cpu", tokenizer=tok, strict=True).eval()
    wn = np.asarray(dm.wavenumbers, dtype=float)
    return m, dm, spec, tgt, wn, cfg.data.patch_size


def mol(s):
    return Chem.MolFromSmiles(s) if s else None


def tanimoto(a, b):
    ma, mb = mol(a), mol(b)
    if ma is None or mb is None:
        return 0.0
    return DataStructs.TanimotoSimilarity(GEN.GetFingerprint(ma), GEN.GetFingerprint(mb))


def mw(s):
    m = mol(s)
    return Descriptors.MolWt(m) if m is not None else float("nan")


def outcome_table(pred):
    rows = []
    for i, r in pred.iterrows():
        ev = evaluate_sample(r["target"], list(r["preds"]))
        cands = ev.unique_smiles[:10]
        rows.append(dict(i=i, target=r["target"], cands=cands, hit=ev.hit_rank() or 0,
                         sim1=tanimoto(r["target"], cands[0]) if cands else 0.0))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- drawing helpers
def mol_img(s, size=(260, 200)):
    m = mol(s)
    return Draw.MolToImage(m, size=size) if m is not None else None


def draw_cell(ax, s, title, color=None, small=None):
    ax.set_xticks([]); ax.set_yticks([])
    img = mol_img(s)
    if img is not None:
        ax.imshow(img)
    for sp in ax.spines.values():
        sp.set_color(color or "#cccccc"); sp.set_linewidth(2.5 if color else 0.6)
    ax.set_title(title, fontsize=7, color=INK, pad=2)
    if small:
        ax.text(0.5, -0.06, small, transform=ax.transAxes, ha="center", va="top", fontsize=5.5, color=MUTED,
                wrap=True)


def fig_top5(tab, rows, path):
    short = lambda s: s if len(s) <= 26 else s[:24] + "…"
    fig, axs = plt.subplots(len(rows), 6, figsize=(7.0, 1.18 * len(rows)))
    for r, (_, row) in enumerate(tab.loc[rows].iterrows()):
        draw_cell(axs[r, 0], row["target"], f"Target ({mw(row['target']):.0f} Da)", small=short(row["target"]))
        for k in range(5):
            ax = axs[r, k + 1]
            if k < len(row["cands"]):
                c = row["cands"][k]
                hit = row["hit"] == k + 1
                d = mw(c) - mw(row["target"])
                lab = (f"#{k + 1}  ✓" if hit else
                       f"#{k + 1}  T={tanimoto(row['target'], c):.2f}" + (f", {d:+.0f} Da" if abs(d) > 0.5 else ""))
                draw_cell(ax, c, lab, OK if hit else BAD, small=short(c))
            else:
                ax.axis("off")
    fig.tight_layout(h_pad=1.2, w_pad=0.3)
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=200)
    plt.close(fig)


def fig_gallery(tab, rows, path_prefix, per_page=10):
    pages = [rows[i:i + per_page] for i in range(0, len(rows), per_page)]
    for p, pr in enumerate(pages, 1):
        fig, axs = plt.subplots(len(pr), 11, figsize=(7.2, 0.82 * len(pr)))
        for r, (_, row) in enumerate(tab.loc[pr].iterrows()):
            draw_cell(axs[r, 0], row["target"], f"target {mw(row['target']):.0f}")
            for k in range(10):
                ax = axs[r, k + 1]
                if k < len(row["cands"]):
                    c = row["cands"][k]
                    hit = row["hit"] == k + 1
                    draw_cell(ax, c, f"{mw(c):.0f} | {tanimoto(row['target'], c):.2f}", OK if hit else None)
                else:
                    ax.axis("off")
        fig.tight_layout(h_pad=0.6, w_pad=0.1)
        fig.savefig(f"{path_prefix}_p{p}.pdf"); fig.savefig(f"{path_prefix}_p{p}.png", dpi=200)
        plt.close(fig)
    return len(pages)


# ---------------------------------------------------------------- attention
@torch.no_grad()
def cross_attention(m, dm, spec, smiles):
    """Cross-attention over memory positions [patches], mean over heads, decoder layers, generated tokens."""
    from matformer.utils.tokenization import tokenize_smiles_list
    ids = tokenize_smiles_list([smiles], dm.tokenizer, dm.max_smiles_len)[0][None]
    for l in m.transformer_decoder.layers:
        l.need_weights = True
    try:
        _, attn, _, _ = m(spec[None], ids[:, :-1])
    finally:
        for l in m.transformer_decoder.layers:
            l.need_weights = False
            l.last_attn_weights = None
    n_tok = int((ids[0, 1:] != dm.tokenizer.pad_token_id).sum())
    return attn[0, :n_tok].mean(0).numpy()          # [n_memory]


def fig_attention(m, dm, spec, wn, P, tab, picks, path):
    fig, axs = plt.subplots(len(picks), 3, figsize=(7.0, 1.9 * len(picks)),
                            gridspec_kw=dict(width_ratios=[3.2, 1, 1]))
    T = spec.shape[1] // P
    edges = wn[:T * P].reshape(T, P)
    for r, (label, i) in enumerate(picks):
        row = tab.loc[i]
        cand = row["cands"][0]
        a = cross_attention(m, dm, spec[i], cand)[-T:]
        a = (a - a.min()) / max(a.max() - a.min(), 1e-12)
        ax = axs[r, 0]
        y = spec[i].numpy()[:T * P]
        for t in range(T):
            ax.axvspan(edges[t, 0], edges[t, -1], color=plt.cm.Oranges(a[t]), alpha=0.55, lw=0)
        ax.plot(wn[:T * P], y, color=INK, lw=0.7)
        ax.set_xlim(wn[T * P - 1], wn[0]); ax.set_yticks([])
        ax.set_title(f"{label}", fontsize=8, loc="left")
        ax.set_xlabel("wavenumber (cm$^{-1}$)" if r == len(picks) - 1 else "", fontsize=7)
        ax.tick_params(labelsize=6)
        draw_cell(axs[r, 1], row["target"], "target")
        hit = row["hit"] == 1
        draw_cell(axs[r, 2], cand, f"#1  T={row['sim1']:.2f}", OK if hit else BAD)
    fig.tight_layout()
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- contrastive
@torch.no_grad()
def embeddings(m, spec, tgt, bs=64):
    S, M = [], []
    for i in range(0, len(spec), bs):
        mem = m.encode(spec[i:i + bs])
        s_lat, v_lat = m._coca_embed(tgt[i:i + bs], mem)
        S.append(v_lat); M.append(s_lat)
    return torch.cat(S).numpy(), torch.cat(M).numpy()


def fig_contrastive(S, M, path):
    import umap
    A = S @ M.T
    n = len(A)
    rank = (A >= np.diag(A)[:, None]).sum(1)
    rk = {k: float((rank <= k).mean() * 100) for k in (1, 5, 10)}
    off = A[~np.eye(n, dtype=bool)]
    emb = umap.UMAP(n_neighbors=15, min_dist=0.2, metric="cosine", random_state=0).fit_transform(np.vstack([S, M]))
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
    axs[0].bar([f"R@{k}" for k in rk], list(rk.values()), color="#3b6ea8", width=0.6)
    for x, v in enumerate(rk.values()):
        axs[0].text(x, v + 1, f"{v:.1f}", ha="center", fontsize=7)
    axs[0].set_ylim(0, 105); axs[0].set_ylabel("%", fontsize=7); axs[0].set_title("(a) retrieval, gallery %d" % n, fontsize=8)
    for i in range(n):
        axs[1].plot([emb[i, 0], emb[n + i, 0]], [emb[i, 1], emb[n + i, 1]], color="#bbbbbb", lw=0.3, zorder=0)
    axs[1].scatter(emb[:n, 0], emb[:n, 1], s=3, color="#3b6ea8", label="spectrum")
    axs[1].scatter(emb[n:, 0], emb[n:, 1], s=3, color="#e07b39", label="SMILES")
    axs[1].set_xticks([]); axs[1].set_yticks([]); axs[1].legend(fontsize=6, frameon=False, markerscale=2)
    axs[1].set_title("(b) UMAP", fontsize=8)
    bins = np.linspace(-0.5, 1, 61)
    axs[2].hist(off, bins=bins, density=True, color="#999999", alpha=0.7, label="unmatched")
    axs[2].hist(np.diag(A), bins=bins, density=True, color="#3b6ea8", alpha=0.7, label="matched")
    axs[2].set_xlabel("cosine similarity", fontsize=7); axs[2].legend(fontsize=6, frameon=False)
    axs[2].set_title("(c) pair similarity", fontsize=8)
    for ax in axs:
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png", dpi=200)
    plt.close(fig)
    return dict(recall=rk, matched_mean=float(np.diag(A).mean()), matched_sd=float(np.diag(A).std()),
                unmatched_mean=float(off.mean()), unmatched_sd=float(off.std()), gallery=n)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--predictions", required=True, help="test_predictions.parquet of the same model")
    p.add_argument("--app-root", default=os.path.expanduser("~/.cache/matformer/app"))
    p.add_argument("--split", default="nist_random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    try:
        os.nice(10)
    except OSError:
        pass

    m, dm, spec, tgt, wn, P = load(a.app_root, a.split, a.ckpt)
    pred = pd.read_parquet(a.predictions)
    # align predictions with the test dataset order by target identity
    dec = [s.replace(" ", "") for s in dm.tokenizer.batch_decode(tgt, skip_special_tokens=True)]
    key = lambda s: Chem.MolToInchiKey(mol(s)) if mol(s) is not None else s
    pos = {key(t): i for i, t in enumerate(pred["target"])}
    order = [pos[key(s)] for s in dec]
    pred = pred.iloc[order].reset_index(drop=True)
    tab = outcome_table(pred)
    info = dict(n=len(tab), top1=float((tab.hit == 1).mean() * 100), top10=float((tab.hit > 0).mean() * 100))

    rng = np.random.default_rng(a.seed)
    # top-5 figure: 2 correct at rank 1, 2 correct at rank 2-5, 1 near miss (Tanimoto >= 0.6), 1 failure (< 0.3)
    def pick(mask, k):
        idx = tab.index[mask].to_numpy()
        return list(rng.choice(idx, size=min(k, len(idx)), replace=False))
    five = tab.cands.map(len) >= 5            # rows that fill all five candidate slots
    top5 = (pick((tab.hit == 1) & five, 2) + pick((tab.hit >= 2) & (tab.hit <= 5) & five, 2)
            + pick((tab.hit == 0) & (tab.sim1 >= 0.6) & five, 1) + pick((tab.hit == 0) & (tab.sim1 < 0.3) & five, 1))
    fig_top5(tab, top5, os.path.join(a.out, "fig_mol_preds_top5"))
    att = [("(a) correct at rank 1", pick(tab.hit == 1, 1)[0]),
           ("(b) near miss", pick((tab.hit != 1) & (tab.sim1 >= 0.5), 1)[0]),
           ("(c) failure", pick((tab.hit == 0) & (tab.sim1 < 0.3), 1)[0])]
    fig_attention(m, dm, spec, wn, P, tab, att, os.path.join(a.out, "fig_mol_preds_attention"))
    gal = list(np.random.default_rng(a.seed).choice(len(tab), size=30, replace=False))
    pages = fig_gallery(tab, gal, os.path.join(a.out, "gallery_random30"))
    g = tab.loc[gal]
    info["gallery"] = dict(pages=pages, rank1=int((g.hit == 1).sum()), within10=int((g.hit > 0).sum()),
                           not_found=int((g.hit == 0).sum()))
    S, M = embeddings(m, spec, tgt)
    info["contrastive"] = fig_contrastive(S, M, os.path.join(a.out, "fig_contrastive_results"))
    info["top5_examples"] = [dict(target=tab.loc[i, "target"], hit_rank=int(tab.loc[i, "hit"]),
                                  sim1=round(float(tab.loc[i, "sim1"]), 3)) for i in top5]
    info["attention_examples"] = [dict(panel=l, target=tab.loc[i, "target"], top1=tab.loc[i, "cands"][0],
                                       hit_rank=int(tab.loc[i, "hit"]), sim1=round(float(tab.loc[i, "sim1"]), 3))
                                  for l, i in att]
    json.dump(info, open(os.path.join(a.out, "examples.json"), "w"), indent=1, default=float)
    print(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
