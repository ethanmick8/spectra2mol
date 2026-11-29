"""Layer-by-layer comparison of trained encoders: what does each encoder layer hold, and what does
the decoder get to read? Meant for the fusion vs no-fusion question (why fusion arms score higher).

For every model and every encoder layer (plus the memory the decoder cross-attends to: the fused
memory with fusion, the last layer without) on the NIST split:

  * linear probe: functional-group presence (utils.augmentations SMARTS) from the layer's patch
    features (flattened, PCA-256 fit on train, logistic regression), macro AUROC on test;
  * patch uniformity: mean cosine similarity between the patches of one spectrum (1 = every patch
    carries the same vector, i.e. the layer has smoothed away where in the spectrum things are);
  * effective rank of the patch features (exp of the singular-value entropy);
  * local detail: ridge regression from each patch vector to that patch's own input absorbances
    (R^2 on test), i.e. how much of the spectrum under a patch is still recoverable there;
  * linear CKA between layers.

CPU only, low priority, nothing written outside --out (same safety as fusion_report).

    uv run python -m matformer.scripts.eval.encoder_layers_report \\
        --ckpt "Full=~/.cache/matformer/checkpoints/xmikgwc0.ckpt" \\
        --ckpt "No fusion=~/.cache/matformer/checkpoints/495zlnhq.ckpt" --out ../revision/model_internals/encoder_layers
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # BLAS (sklearn/numpy) too
    os.environ.setdefault(_v, "8")

import argparse  # noqa: E402
import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from matformer.evaluation.fragment_plots import DOUBLE, PALETTE, _save  # noqa: E402
from matformer.scripts.eval.fusion_report import CONF_DIR, _cka, _slug  # noqa: E402

MIN_POS_TEST, MIN_POS_TRAIN = 15, 40


def load_split_data(app_root: str, split: str):
    import matformer.main  # noqa: F401
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "data=nist", f"paths.project_root={app_root}", "data.n_cpus=0", "data.augmentations=[]",
            "data.use_cache=false", f"data.split_manifest={app_root}/data/smiles_ir/splits/{split}.parquet"])
    dm = instantiate(cfg.data, data_ref=pd.read_parquet(cfg.data.data_path))
    dm.setup("fit")
    out = {}
    for part, ds in [("train", dm.train_dataset), ("test", dm.test_dataloader().dataset)]:
        spec = torch.stack([ds[i][0] for i in range(len(ds))])
        out[part] = (spec, list(ds.smiles_strs))
    return out


def fg_labels(smiles: list[str]) -> pd.DataFrame:
    from matformer.utils.augmentations import _FG_PATTERNS, _fg_keys
    rows = [set(_fg_keys(s)) for s in smiles]
    return pd.DataFrame([[int(k in r) for k in _FG_PATTERNS] for r in rows], columns=list(_FG_PATTERNS))


def load_model(path: str, app_root: str):
    import torch as _t
    from hydra.utils import get_class
    hp = _t.load(path, map_location="cpu", weights_only=False)["hyper_parameters"]
    tok = {"_target_": "transformers.AutoTokenizer.from_pretrained",
           "pretrained_model_name_or_path": f"{app_root}/data/smiles_ir/ma_tokenizer"}
    cls = get_class("matformer.models.transformer_vit.SmilesViT")
    m = cls.load_from_checkpoint(path, map_location="cpu", tokenizer=tok, strict=True)
    m.eval()
    return m, hp


@torch.no_grad()
def layer_features(m, spec: torch.Tensor, bs: int = 64):
    """[n_layers + 1] list of [N, T, D] arrays: each encoder layer, then the decoder memory."""
    caps = []
    hooks = [l.register_forward_hook(lambda mod, i, o: caps.append(o[0] if isinstance(o, tuple) else o))
             for l in m.transformer_encoder.layers]
    L = len(m.transformer_encoder.layers)
    per_layer, memory = [[] for _ in range(L)], []
    try:
        for i in range(0, len(spec), bs):
            caps.clear()
            mem = m.encode(spec[i:i + bs])
            for k in range(L):
                per_layer[k].append(caps[k].float().numpy())
            memory.append(mem.float().numpy())
    finally:
        for h in hooks:
            h.remove()
    return [np.concatenate(x) for x in per_layer] + [np.concatenate(memory)]


def uniformity(X):
    Xn = X / np.linalg.norm(X, axis=-1, keepdims=True).clip(1e-8)
    G = np.einsum("ntd,nsd->nts", Xn, Xn)
    T = X.shape[1]
    return float(((G.sum((1, 2)) - T) / (T * (T - 1))).mean())


def eff_rank(X):
    Z = X.reshape(-1, X.shape[-1])
    Z = Z - Z.mean(0)
    s = np.linalg.svd(Z[:: max(1, len(Z) // 8000)], compute_uv=False)
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def local_r2(Ftr, Fte, Str, Ste):
    """R^2 of a ridge map patch vector -> the patch's own input values (fit on train)."""
    from sklearn.linear_model import Ridge
    N, T, D = Ftr.shape
    P = Str.shape[1] // T
    Ytr = Str[:, : T * P].reshape(N, T, P).reshape(-1, P)
    Yte = Ste[:, : T * P].reshape(len(Fte), T, P).reshape(-1, P)
    r = Ridge(alpha=10.0).fit(Ftr.reshape(-1, D), Ytr)
    pred = r.predict(Fte.reshape(-1, D))
    return float(1 - ((pred - Yte) ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum())


def probe(Xtr, Xte, Ytr, Yte, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    A, B = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
    sc = StandardScaler().fit(A)
    pca = PCA(256, random_state=seed).fit(sc.transform(A))
    A, B = pca.transform(sc.transform(A)), pca.transform(sc.transform(B))
    out = {}
    for c in Ytr.columns:
        clf = LogisticRegression(C=0.1, max_iter=3000).fit(A, Ytr[c])
        out[c] = roc_auc_score(Yte[c], clf.predict_proba(B)[:, 1])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", action="append", required=True, help="NAME=path/to/best-model.ckpt")
    p.add_argument("--app-root", default=os.path.expanduser("~/.cache/matformer/app"))
    p.add_argument("--split", default="nist_random")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--no-fg", action="store_true", help="skip the (slow) functional-group probe")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    os.nice(15)
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    data = load_split_data(args.app_root, args.split)
    Ytr, Yte = fg_labels(data["train"][1]), fg_labels(data["test"][1])
    keep = [c for c in Ytr.columns if Yte[c].sum() >= MIN_POS_TEST and Ytr[c].sum() >= MIN_POS_TRAIN
            and (len(Yte) - Yte[c].sum()) >= MIN_POS_TEST]
    Ytr, Yte = Ytr[keep], Yte[keep]
    print(f"[data] train {len(Ytr)}, test {len(Yte)}; probing {len(keep)} groups: {', '.join(keep)}")

    rows, ckas, names = [], {}, []
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        path = os.path.expanduser(path)
        names.append(name)
        m, hp = load_model(path, args.app_root)
        fusion = (hp.get("encoder_fusion") or {}).get("method") if m.encoder_fusion is not None else None
        print(f"[model] {name}: fusion={fusion}")
        Ftr = layer_features(m, data["train"][0])
        Fte = layer_features(m, data["test"][0])
        L = len(Ftr) - 1
        labels = [f"L{k + 1}" for k in range(L)] + ["memory"]
        for k, lab in enumerate(labels):
            pr = {} if args.no_fg else probe(Ftr[k], Fte[k], Ytr, Yte)
            rows.append(dict(model=name, layer=lab, fusion=fusion or "none", uniformity=uniformity(Fte[k]),
                             eff_rank=eff_rank(Fte[k]), fg_auroc=float(np.mean(list(pr.values()))) if pr else np.nan,
                             local_r2=local_r2(Ftr[k], Fte[k], data["train"][0].numpy(), data["test"][0].numpy()),
                             **{f"auroc_{c}": v for c, v in pr.items()}))
            print(f"   {lab:7s} AUROC {rows[-1]['fg_auroc']:.3f}  uniformity {rows[-1]['uniformity']:.3f}  "
                  f"eff.rank {rows[-1]['eff_rank']:.1f}  local R2 {rows[-1]['local_r2']:.3f}")
        T = [torch.tensor(f.reshape(-1, f.shape[-1])) for f in Fte]
        ckas[name] = pd.DataFrame([[_cka(a, b) for b in T] for a in T], index=labels, columns=labels)
        ckas[name].to_csv(os.path.join(args.out, f"cka_{_slug(name)}.csv"))
        del m

    df = pd.DataFrame(rows)
    old = os.path.join(args.out, "layers.csv")
    if args.no_fg and os.path.exists(old):   # keep the FG probe from an earlier full run
        prev = pd.read_csv(old).set_index(["model", "layer"])
        fg_cols = [c for c in prev.columns if c.startswith("auroc_") or c == "fg_auroc"]
        df = df.drop(columns=[c for c in fg_cols if c in df.columns]).join(prev[fg_cols], on=["model", "layer"])
    df.to_csv(old, index=False)
    with open(os.path.join(args.out, "probe_groups.json"), "w") as f:
        json.dump(dict(groups=keep, n_train=len(Ytr), n_test=len(Yte),
                       pos_test=Yte.sum().astype(int).to_dict()), f, indent=1)

    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.0))
    for i, name in enumerate(names):
        d = df[df.model == name]
        enc = d[d.layer != "memory"]
        x = np.arange(1, len(enc) + 1)
        for ax, col in zip(axes, ["fg_auroc", "local_r2", "uniformity", "eff_rank"]):
            ax.plot(x, enc[col], marker="o", ms=3, lw=1.3, color=PALETTE[i], label=name)
            ax.scatter([len(enc) + 1.3], d[d.layer == "memory"][col], marker="D", s=22, color=PALETTE[i],
                       edgecolor="white", lw=0.6, zorder=3)
    for ax, t in zip(axes, ["FG probe (macro AUROC)", "local detail (R² of own patch)",
                            "patch uniformity (cosine)", "effective rank"]):
        L = int(df[df.layer != "memory"].groupby("model").size().max())
        ax.set_xticks(list(range(1, L + 1)) + [L + 1.3], [f"L{k}" for k in range(1, L + 1)] + ["mem."])
        ax.set_title(t, loc="left", fontsize=6.5)
        ax.tick_params(axis="x", labelsize=5)
    fig.supxlabel("encoder layer  (◆ = memory the decoder cross-attends to)", fontsize=6.5)
    axes[0].legend(frameon=False, fontsize=5.5)
    fig.tight_layout()
    _save(fig, os.path.join(args.out, "fig_encoder_layers.pdf"))

    fig, axes = plt.subplots(1, len(names), figsize=(DOUBLE, DOUBLE / len(names) + 0.3))
    for ax, name in zip(np.atleast_1d(axes), names):
        C = ckas[name].values
        ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
        for a in range(C.shape[0]):
            for b in range(C.shape[1]):
                ax.text(b, a, f"{C[a, b]:.2f}", ha="center", va="center", fontsize=4.2,
                        color="white" if C[a, b] > 0.7 else "black")
        ax.set_xticks(range(C.shape[0]), [c.replace("memory", "mem") for c in ckas[name].columns], fontsize=5)
        ax.set_yticks(range(C.shape[0]), [c.replace("memory", "mem") for c in ckas[name].index], fontsize=5)
        ax.set_title(name, loc="left", fontsize=7)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    _save(fig, os.path.join(args.out, "fig_encoder_cka.pdf"))
    print(f"[done] {args.out}")


if __name__ == "__main__":
    main()
