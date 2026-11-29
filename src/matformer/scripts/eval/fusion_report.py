"""What the full model learned: encoder-layer fusion (identity Choquet) and decoder MoE-LOSN.

Reads trained checkpoints and the NIST test split, and writes figures + tables of

  1. the learned fusion measure: Möbius coefficients m_l, m_ll' per feature group, Shapley
     importance of each encoder layer (static, from the weights);
  2. how fusion acts on test spectra: an exact per-layer decomposition of the fused memory at
     every patch, the share carried by the pair (min) terms, which layer is the smaller one
     in each pair, and the similarity (linear CKA) of each layer to the fused memory;
  3. the decoder MoE-LOSN: learned rank weights per decoder layer, which expert occupies which
     rank slot, and the expert-output norm gaps that decide the order;
  4. inference-time knock-outs scored by teacher forcing (no retraining): fusion pair terms
     off, last layer only, uniform layer mean; LOSN rank weights uniform / reversed / set to
     the dense-FFN-equivalent w = 1, b = 0.

Safe to run beside training: everything runs on this machine's CPU (CUDA is hidden before
torch is imported) at low priority with a bounded thread count, and nothing is written to
W&B or the cluster. The only cluster access is the optional checkpoint fetch, a read-only
`cat` of the checkpoint file at the lowest CPU / IO priority on a worker pod.

    # checkpoints for every finished seed of queue job nist:full (fetched once, then cached)
    uv run python -m matformer.scripts.eval.fusion_report --queue nist:full \\
        --app-root ~/.cache/matformer/app --out ../revision/model_internals

    # explicit checkpoints
    ... --ckpt s1=/path/best-model.ckpt --ckpt s2=/path/best-model.ckpt

--app-root mirrors the /app paths the data config uses (data/smiles_ir/IR_exp_data_filtered_v2
.parquet, ma_tokenizer/, form_tokenizer_{exp,sim}/, splits/nist_random.parquet); missing
files are fetched with --fetch.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # never touch a GPU
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from contextlib import contextmanager  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from matformer.evaluation.fragment_plots import DOUBLE, PALETTE, SINGLE, _save  # noqa: E402  (rcParams)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
QUEUE_STATE = os.path.join(ROOT, "kube", "ray", "queue", "revision_state.json")
CONF_DIR = os.path.join(ROOT, "src", "matformer", "conf")
APP_FILES = ["data/smiles_ir/IR_exp_data_filtered_v2.parquet", "data/smiles_ir/ma_tokenizer",
             "data/smiles_ir/form_tokenizer_exp", "data/smiles_ir/form_tokenizer_sim",
             "data/smiles_ir/splits/nist_random.parquet", "data/smiles_ir/splits/nist_random.json"]
DIV = "RdBu_r"      # diverging: blue = redundancy (negative), red = complementarity (positive)
SEQ = "Blues"
SEED_STYLE = ["-", "--", ":"]


# ---------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------

def _pod(explicit: str | None) -> str:
    if explicit:
        return explicit
    out = subprocess.run(["kubectl", "get", "pods", "-o", "name"], capture_output=True, text=True,
                         check=True).stdout.split()
    workers = [p.split("/", 1)[1] for p in out if "worker" in p]
    if not workers:
        raise RuntimeError("no Ray worker pod found; pass --pod")
    return workers[0]


def _kcat(pod: str, remote: str, local: str):
    """Read-only copy of one file from a pod at the lowest CPU/IO priority."""
    os.makedirs(os.path.dirname(local), exist_ok=True)
    tmp = local + ".part"
    size = int(subprocess.run(["kubectl", "exec", pod, "-c", "ray-worker", "--", "stat", "-c", "%s", remote],
                              capture_output=True, text=True, check=True).stdout)
    for attempt in range(3):   # kubectl exec streams can drop silently; retry until the size matches
        with open(tmp, "wb") as f:
            subprocess.run(["kubectl", "exec", pod, "-c", "ray-worker", "--", "nice", "-n", "19",
                            "ionice", "-c3", "cat", remote], stdout=f, check=True)
        if os.path.getsize(tmp) == size:
            os.replace(tmp, local)
            return
        print(f"[fetch] {remote}: got {os.path.getsize(tmp)} of {size} bytes, retrying")
    os.remove(tmp)
    raise RuntimeError(f"could not copy {remote} completely")


def _ktar(pod: str, remote_root: str, rels: list[str], local_root: str):
    os.makedirs(local_root, exist_ok=True)
    p = subprocess.Popen(["kubectl", "exec", pod, "-c", "ray-worker", "--", "nice", "-n", "19",
                          "ionice", "-c3", "tar", "-C", remote_root, "-cf", "-", *rels],
                         stdout=subprocess.PIPE)
    subprocess.run(["tar", "-C", local_root, "-xf", "-"], stdin=p.stdout, check=True)
    if p.wait() != 0:
        raise RuntimeError("remote tar failed")


def resolve_checkpoints(args) -> list[tuple[str, str]]:
    runs = [tuple(c.split("=", 1)) for c in args.ckpt]
    if args.queue:
        with open(args.queue_state) as f:
            st = json.load(f)
        keys = sorted(k for k in st if re.fullmatch(re.escape(args.queue) + r":s\d+", k))
        for k in keys:
            rid = st[k].get("run_id")
            if st[k].get("status") != "done" or not rid:
                print(f"[queue] {k}: not finished yet, skipped")
                continue
            path = os.path.join(args.cache_dir, "checkpoints", f"{rid}.ckpt")
            if not os.path.exists(path):
                if not args.fetch:
                    raise FileNotFoundError(f"{path} missing; rerun with --fetch")
                print(f"[fetch] {rid} best-model.ckpt (read-only, nice 19 / idle IO)")
                _kcat(_pod(args.pod), f"/app/data/outputs/checkpoints/{rid}/best-model.ckpt", path)
            runs.append((f"{k.rsplit(':', 1)[1]} ({rid})", path))
    if not runs:
        raise SystemExit("no checkpoints: pass --queue and/or --ckpt")
    return runs


def ensure_app_root(args):
    missing = [r for r in APP_FILES if not os.path.exists(os.path.join(args.app_root, r))]
    if missing:
        if not args.fetch:
            raise FileNotFoundError(f"missing under --app-root: {missing}; rerun with --fetch")
        print(f"[fetch] {len(missing)} data/tokenizer files (read-only, nice 19 / idle IO)")
        _ktar(_pod(args.pod), "/app", missing, args.app_root)


def load_test_data(app_root: str, split: str):
    import matformer.main  # noqa: F401  registers base_config and the ${eval:} resolver (no Ray connect)
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "data=nist", f"paths.project_root={app_root}", "data.n_cpus=0", "data.augmentations=[]",
            "data.use_cache=false", f"data.split_manifest={app_root}/data/smiles_ir/splits/{split}.parquet"])
    dm = instantiate(cfg.data, data_ref=pd.read_parquet(cfg.data.data_path))
    dm.setup("test")
    ds = dm.test_dataloader().dataset
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0,
                                         collate_fn=dm.test_dataloader().collate_fn)
    batches = [(b[0], b[1]) for b in loader]
    return batches, np.asarray(dm.wavenumbers, dtype=float), cfg.data.patch_size


def load_model(path: str, app_root: str):
    from matformer.models.transformer_vit import SmilesViT
    tok = {"_target_": "transformers.AutoTokenizer.from_pretrained",
           "pretrained_model_name_or_path": f"{app_root}/data/smiles_ir/ma_tokenizer"}
    m = SmilesViT.load_from_checkpoint(path, map_location="cpu", tokenizer=tok, strict=True)
    m.eval()
    if getattr(m.encoder_fusion, "method", None) != "choquet_id":
        raise ValueError(f"{path}: encoder fusion is {getattr(m.encoder_fusion, 'method', None)!r}, "
                         "this report covers choquet_id")
    return m


def moe_blocks(m):
    from matformer.models.components.moe import MoEBlock
    return [l.feed_forward for l in m.transformer_decoder.layers if isinstance(l.feed_forward, MoEBlock)]


# ---------------------------------------------------------------------------------------------
# 1. the learned fusion measure (static)
# ---------------------------------------------------------------------------------------------

def mobius(m) -> tuple[np.ndarray, np.ndarray]:
    """(v [G, L], W [G, L, L] symmetric with zero diagonal), normalised so mu(N) = 1."""
    agg = m.encoder_fusion.aggregator
    with torch.no_grad():
        v, w = agg.get_mobius_capacities()
    G, L = v.shape
    W = np.zeros((G, L, L))
    W[:, agg.i_idx.numpy(), agg.j_idx.numpy()] = w.numpy()
    return v.numpy(), W + W.transpose(0, 2, 1)


def shapley(v, W):
    """Shapley value of each criterion for a 2-additive measure: m_k + 1/2 sum_l m_kl."""
    return v + 0.5 * W.sum(-1)


# ---------------------------------------------------------------------------------------------
# 2./3. activations on the test set
# ---------------------------------------------------------------------------------------------

@torch.no_grad()
def collect(m, batches, pad_id: int = 0):
    """One teacher-forced pass that records fusion inputs/outputs and MoE rank orders."""
    v, W = mobius(m)
    vt, Wt = torch.tensor(v, dtype=torch.float32), torch.tensor(W, dtype=torch.float32)
    G, L = v.shape
    cap = {}
    h = m.encoder_fusion.register_forward_hook(lambda mod, i, o: cap.update(x=i[0], y=o))
    blocks = moe_blocks(m)
    n_exp = blocks[0].num_experts
    occ = np.zeros((len(blocks), n_exp, n_exp))           # [layer, expert, slot]
    gap = [[] for _ in blocks]                             # relative norm gap between adjacent slots
    share_sum, pair_sum, n_spec = None, None, 0
    minwin = np.zeros((L, L))
    feats = {k: [] for k in range(L + 1)}                  # CKA samples per layer + fused
    try:
        for spec, tgt in batches:
            m(spec, tgt[:, :-1])
            x = cap["x"].transpose(1, 2)                   # [B, T, L, D]
            y = cap["y"]                                   # [B, T, D]
            B, T, _, D = x.shape
            xg = x.reshape(B, T, L, G, D // G).permute(0, 1, 3, 4, 2)   # [B, T, G, g, L]
            mins = torch.minimum(xg.unsqueeze(-1), xg.unsqueeze(-2))      # [B, T, G, g, L, L]
            single = xg * vt[None, None, :, None, :]
            pair_k = 0.5 * (mins * Wt[None, None, :, None]).sum(-1)       # half of each pair to each member
            contrib = (single + pair_k).permute(0, 1, 4, 2, 3).reshape(B, T, L, D)
            assert torch.allclose(contrib.sum(2), y, atol=1e-3 * y.abs().max())
            yy = (y * y).sum(-1, keepdim=True)
            share = ((contrib * y.unsqueeze(2)).sum(-1) / yy.clamp_min(1e-12))   # [B, T, L] sums to 1
            pair_vec = (pair_k.sum(-1)).reshape(B, T, D)                        # all pair terms
            pair_frac = pair_vec.norm(dim=-1) / y.norm(dim=-1)
            share_sum = share.sum(0) if share_sum is None else share_sum + share.sum(0)
            pair_sum = pair_frac.sum(0) if pair_sum is None else pair_sum + pair_frac.sum(0)
            n_spec += B
            less = (xg.unsqueeze(-1) < xg.unsqueeze(-2)).float().mean(dim=(0, 1, 2, 3))   # [L, L]
            minwin += less.numpy() * B
            for k in range(L):
                feats[k].append(x[:, :, k].reshape(-1, D))
            feats[L].append(y.reshape(-1, D))
            tok = (tgt[:, :-1] != pad_id).reshape(-1).numpy()
            for i, blk in enumerate(blocks):
                ro = blk.last_indices.numpy()[tok]                    # [N, K] expert ranked k-th
                for slot in range(ro.shape[1]):
                    np.add.at(occ[i, :, slot], ro[:, slot], 1)
                nrm = blk.last_expert_outputs.norm(dim=-1).numpy()[tok]   # [N, E]
                s = -np.sort(-nrm, axis=1)
                gap[i].append((s[:, :-1] - s[:, 1:]) / s[:, :1])
    finally:
        h.remove()
    X = {k: torch.cat(v_) for k, v_ in feats.items()}
    names = [f"L{k + 1}" for k in range(L)] + ["fused"]
    cka = np.array([[_cka(X[a], X[b]) for b in range(L + 1)] for a in range(L + 1)])
    joint = occ / occ.sum(axis=(1, 2), keepdims=True)                     # [layer, expert, slot]
    pe, ps = joint.sum(2, keepdims=True), joint.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(joint * np.log2(joint / (pe * ps)), axis=(1, 2))      # bits, max log2(8) = 3
    return dict(share=(share_sum / n_spec).numpy(), pair_frac=(pair_sum / n_spec).numpy(), slot_mi=mi,
                minwin=minwin / n_spec, cka=pd.DataFrame(cka, index=names, columns=names),
                occ=occ / occ.sum(axis=(1, 2), keepdims=True) * n_exp,
                gap=[np.concatenate(g).mean(0) for g in gap])


def _cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = (Y.T @ X).pow(2).sum()
    return float(hsic / ((X.T @ X).pow(2).sum().sqrt() * (Y.T @ Y).pow(2).sum().sqrt()))


# ---------------------------------------------------------------------------------------------
# 4. inference-time knock-outs (teacher forced)
# ---------------------------------------------------------------------------------------------

@contextmanager
def knockout(m, name: str):
    fu, agg = m.encoder_fusion, m.encoder_fusion.aggregator
    blocks = moe_blocks(m)
    saved_fwd, saved_caps = fu.forward, agg.get_mobius_capacities
    saved_w = [(b.losn_weights.data.clone(), b.bias.data.clone()) for b in blocks]
    try:
        if name == "fusion: pair terms off":
            def caps():
                v, w = saved_caps()
                return v / v.sum(1, keepdim=True), torch.zeros_like(w)
            agg.get_mobius_capacities = caps
        elif name == "fusion: last layer only":
            fu.forward = lambda x: x[:, -1]
        elif name == "fusion: uniform mean":
            fu.forward = lambda x: x.mean(1)
        elif name.startswith("fusion: drop L"):
            k = int(name.rsplit("L", 1)[1]) - 1
            def caps():
                v, w = saved_caps()
                keep = torch.ones_like(v)
                keep[:, k] = 0
                i, j = agg.i_idx, agg.j_idx
                w = w * keep[:, i] * keep[:, j]
                v = v * keep
                Z = v.sum(1, keepdim=True) + w.sum(1, keepdim=True)
                return v / Z, w / Z
            agg.get_mobius_capacities = caps
        elif name.startswith("LOSN"):
            for b, (w, bias) in zip(blocks, saved_w):
                if name == "LOSN: uniform rank weights":
                    b.losn_weights.data[:] = w.mean()
                elif name == "LOSN: reversed rank order":
                    b.losn_weights.data[:] = w.flip(0)
                elif name == "LOSN: w = 1, b = 0 (dense FFN)":
                    b.losn_weights.data[:] = 1.0
                    b.bias.data[:] = 0.0
        elif name != "full model":
            raise ValueError(name)
        yield
    finally:
        fu.forward = saved_fwd
        agg.get_mobius_capacities = saved_caps
        for b, (w, bias) in zip(blocks, saved_w):
            b.losn_weights.data.copy_(w)
            b.bias.data.copy_(bias)


KNOCKOUTS = ["full model", "fusion: pair terms off", *[f"fusion: drop L{k}" for k in range(1, 7)],
             "fusion: uniform mean", "fusion: last layer only",
             "LOSN: uniform rank weights", "LOSN: reversed rank order", "LOSN: w = 1, b = 0 (dense FFN)"]
INIT_PAIR_ABS = 0.442   # mean sum_kl |m_kl| per group at the random init (20 draws, K = 6)


@torch.no_grad()
def teacher_forced(m, batches, pad_id: int = 0):
    """Per-spectrum token accuracy, whole-sequence correctness and mean NLL (nats/token)."""
    acc, seq, nll = [], [], []
    for spec, tgt in batches:
        logits = m(spec, tgt[:, :-1])[0].float()
        lab = tgt[:, 1:]
        mask = lab != pad_id
        right = (logits.argmax(-1) == lab) & mask
        lp = torch.log_softmax(logits, -1).gather(-1, lab.unsqueeze(-1)).squeeze(-1)
        n = mask.sum(1).clamp_min(1)
        acc.append((right.sum(1) / n).numpy())
        seq.append((right.sum(1) == mask.sum(1)).float().numpy())
        nll.append((-(lp * mask).sum(1) / n).numpy())
    return np.concatenate(acc), np.concatenate(seq), np.concatenate(nll)


def paired_ci(a, b, n_boot=2000, seed=0):
    """Mean of b - a with a percentile bootstrap CI over spectra."""
    rng = np.random.default_rng(seed)
    d = b - a
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------

def _mobius_matrix(v, W):
    """Lower triangle + diagonal: m_l on the diagonal, m_ll' below (upper left blank)."""
    M = np.where(np.tril(np.ones_like(W[0]), -1).astype(bool), W.mean(0), np.nan)
    np.fill_diagonal(M, v.mean(0))
    return M


def fig_measure(measures, path):
    S = len(measures)
    fig, axes = plt.subplots(S, 3, figsize=(DOUBLE, 2.1 * S), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]),
                             layout="constrained")
    axes = np.atleast_2d(axes)
    L = measures[0][1].shape[1]
    lim = max(np.nanmax(np.abs(_mobius_matrix(v, W))) for _, v, W in measures)
    for r, (name, v, W) in enumerate(measures):
        ax = axes[r, 0]
        M = _mobius_matrix(v, W)
        im = ax.imshow(M, cmap=DIV, vmin=-lim, vmax=lim)
        for i in range(L):
            for j in range(i + 1):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5,
                        color="white" if abs(M[i, j]) > 0.6 * lim else "black")
        ax.set_xticks(range(L), [f"L{k + 1}" for k in range(L)])
        ax.set_yticks(range(L), [f"L{k + 1}" for k in range(L)])
        ax.set_title(f"{name}\nMöbius coeff. (8-group mean)", loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=5.5)

        ax = axes[r, 1]
        phi = shapley(v, W)                                     # [G, L]
        G = phi.shape[0]
        for g in range(G):
            ax.plot(range(1, L + 1), phi[g], color="#BBBBBB", lw=0.7, marker="o", ms=2, zorder=1)
        ax.plot(range(1, L + 1), phi.mean(0), color=PALETTE[0], lw=2, marker="o", ms=4, zorder=2,
                label="mean over groups")
        ax.plot(range(1, L + 1), v.mean(0), color=PALETTE[1], lw=1.2, ls="--", marker="s", ms=3,
                zorder=2, label="singleton $m_\\ell$ only")
        ax.axhline(1 / L, color="#666666", lw=0.7, ls=":")
        ax.text(L + 0.1, 1 / L, "1/L", fontsize=5.5, va="center", color="#666666")
        ax.set_xticks(range(1, L + 1), [f"L{k}" for k in range(1, L + 1)])
        ax.set_ylabel("Shapley importance $\\phi_\\ell$")
        ax.plot([], [], color="#BBBBBB", lw=0.7, marker="o", ms=2, label="each feature group")
        ax.set_title("Layer importance", loc="left")
        ax.legend(frameon=False, loc="upper right")

        ax = axes[r, 2]
        iu = np.tril_indices(L, -1)
        pairs = W[:, iu[0], iu[1]]                             # [G, P]
        order = np.argsort(-np.abs(pairs.mean(0)))
        lab = [f"L{iu[1][k] + 1}·L{iu[0][k] + 1}" for k in order]
        for g in range(G):
            ax.scatter(range(len(order)), pairs[g, order], s=5, color="#AAAAAA", zorder=1, lw=0)
        mu = pairs.mean(0)[order]
        ax.bar(range(len(order)), mu, color=[PALETTE[5] if x > 0 else PALETTE[0] for x in mu],
               width=0.7, zorder=0)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(range(len(order)), lab, rotation=70, fontsize=5)
        ax.set_ylabel("$m_{\\ell\\ell'}$")
        tot = np.abs(pairs).sum(1).mean()
        ax.set_title(f"Pair interactions m$_{{\\ell\\ell'}}$ (note scale)\n"
                     f"Σ|m$_{{\\ell\\ell'}}$| = {tot:.1e} per group; init ≈ {INIT_PAIR_ABS:.2f}", loc="left")
    _save(fig, path)


def _patch_edges(wn, P, T):
    edges = [wn[t * P] for t in range(T)] + [wn[min(T * P, len(wn)) - 1]]
    return np.asarray(edges)


def fig_contrib(acts, wn, P, mean_spec, path):
    S = len(acts)
    fig, axes = plt.subplots(1 + S, 2, figsize=(DOUBLE, 0.7 + 1.75 * S),
                             gridspec_kw=dict(height_ratios=[0.45] + [1] * S, width_ratios=[1, 0.02]))
    T, L = acts[0][1]["share"].shape
    e = _patch_edges(wn, P, T)
    ctr = 0.5 * (e[:-1] + e[1:])
    ax = axes[0, 0]
    ax.fill_between(wn[: T * P], mean_spec[: T * P], color="#BBBBBB", lw=0)
    ax.set_xlim(e[-1], e[0])
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("mean NIST test spectrum (model input)", loc="left", fontsize=6.5)
    axes[0, 1].axis("off")
    lim = max(np.abs(a["share"] - 1 / L).max() for _, a in acts)
    for r, (name, a) in enumerate(acts):
        ax = axes[1 + r, 0]
        im = ax.pcolormesh(e, np.arange(L + 1) + 0.5, (a["share"] - 1 / L).T, cmap=DIV, vmin=-lim, vmax=lim)
        for t in range(T):
            for k in range(L):
                ax.text(ctr[t], k + 1, f"{100 * a['share'][t, k]:.0f}", ha="center", va="center", fontsize=4.3,
                        color="white" if abs(a["share"][t, k] - 1 / L) > 0.7 * lim else "black")
        ax.set_xlim(e[-1], e[0])
        ax.set_yticks(range(1, L + 1), [f"L{k}" for k in range(1, L + 1)])
        ax.set_ylabel(f"{name}\nencoder layer")
        if r < S - 1:
            ax.set_xticklabels([])
        cb = fig.colorbar(im, cax=axes[1 + r, 1])
        cb.set_label("share − 1/L", fontsize=6)
        cb.ax.tick_params(labelsize=5.5)
    axes[-1, 0].set_xlabel("wavenumber (cm$^{-1}$); one cell per patch, numbers = % of the fused memory "
                           "(projection onto Ĥ, sums to 100 per patch)")
    fig.tight_layout(h_pad=0.4)
    _save(fig, path)


def fig_cka(acts, path):
    S = len(acts)
    fig, axes = plt.subplots(1, S, figsize=(min(DOUBLE, 3.0 * S), 2.6))
    axes = np.atleast_1d(axes)
    for ax, (name, a) in zip(axes, acts):
        C = a["cka"].values
        im = ax.imshow(C, cmap=SEQ, vmin=0, vmax=1)
        for i in range(C.shape[0]):
            for j in range(C.shape[1]):
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=5,
                        color="white" if C[i, j] > 0.7 else "black")
        ax.set_xticks(range(C.shape[0]), a["cka"].columns, fontsize=6)
        ax.set_yticks(range(C.shape[0]), a["cka"].index, fontsize=6)
        ax.set_title(f"{name}: linear CKA", loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02).ax.tick_params(labelsize=5.5)
    _save(fig, path)


def fig_losn(losn, acts, path):
    """losn: [(name, w [layers, K], b [layers])]."""
    S = len(losn)
    nl = losn[0][1].shape[0]
    fig = plt.figure(figsize=(DOUBLE, 1.9 + 1.55 * S))
    gs = fig.add_gridspec(1 + S, nl, height_ratios=[1.25] + [1] * S)
    for i in range(nl):
        ax = fig.add_subplot(gs[0, i])
        for s, (name, w, b) in enumerate(losn):
            K = w.shape[1]
            ax.plot(range(1, K + 1), w[i], color=PALETTE[0], ls=SEED_STYLE[s % 3], marker="o", ms=2.5,
                    lw=1.2, label=f"{name} (b = {b[i]:+.2f})")
        ax.axhline(1, color="#666666", lw=0.7, ls=":")
        ax.set_title(f"decoder layer {i + 1}", loc="left")
        ax.set_xticks(range(1, K + 1))
        ax.set_xlabel("rank slot (1 = largest ‖FFN$_e$(x)‖)", fontsize=5.5)
        if i == 0:
            ax.set_ylabel("rank weight $w_k$")
        ax.legend(frameon=False, fontsize=5)
    for s, (name, a) in enumerate(acts):
        for i in range(nl):
            ax = fig.add_subplot(gs[1 + s, i])
            O = a["occ"][i]
            im = ax.imshow(O, cmap=SEQ, vmin=0, vmax=0.3, aspect="auto")
            ax.text(0.98, 1.02, f"MI = {a['slot_mi'][i]:.3f} bits", transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=5)
            K = O.shape[0]
            ax.set_xticks(range(K), range(1, K + 1), fontsize=5)
            ax.set_yticks(range(K), [f"E{e + 1}" for e in range(K)], fontsize=5)
            if i == 0:
                ax.set_ylabel(f"{name}\nexpert")
            if s == S - 1:
                ax.set_xlabel("rank slot")
            if s == 0 and i == 0:
                ax.set_title("P(slot | expert) on test tokens (uniform = 0.125)", loc="left", fontsize=6.5,
                             pad=9)
    fig.tight_layout()
    _save(fig, path)


def fig_knockouts(ko: pd.DataFrame, path):
    names = [n for n in KNOCKOUTS if n != "full model"]
    seeds = list(ko.run.unique())
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.27 * len(names) + 1.0), sharey=True)
    for ax, metric, xl, lim, scale in zip(
            axes, ["token_acc", "nll"], ["Δ teacher-forced token accuracy (pp)", "Δ NLL (nats / token)"],
            [(-16, 1.5), (-0.03, 0.75)], [100, 1]):
        for s_, run in enumerate(seeds):
            d = ko[(ko.run == run) & (ko.metric == metric)].set_index("condition").loc[names]
            y = np.arange(len(names)) + (s_ - (len(seeds) - 1) / 2) * 0.24
            x, lo, hi = scale * d["delta"].values, scale * d["lo"].values, scale * d["hi"].values
            inside = (x >= lim[0]) & (x <= lim[1])
            ax.errorbar(x[inside], y[inside], xerr=[(x - lo)[inside], (hi - x)[inside]], fmt="o", ms=3,
                        color=PALETTE[s_], lw=1, capsize=1.5, label=run)
            for xi, yi in zip(x[~inside], y[~inside]):
                edge = lim[0] if xi < lim[0] else lim[1]
                ax.plot(edge, yi, marker="<" if xi < lim[0] else ">", ms=4, color=PALETTE[s_], clip_on=False)
                ax.text(edge + (0.02 if xi < lim[0] else -0.02) * (lim[1] - lim[0]), yi, f"{xi:+.1f}",
                        va="center", ha="left" if xi < lim[0] else "right", fontsize=5, color=PALETTE[s_])
        ax.axvline(0, color="black", lw=0.6)
        for k, n in enumerate(names[:-1]):
            if n.split(":")[0] != names[k + 1].split(":")[0]:
                ax.axhline(k + 0.5, color="#BBBBBB", lw=0.6)
        ax.set_xlim(*lim)
        ax.set_xlabel(xl)
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
    axes[0].legend(frameon=False, loc="lower left", fontsize=5.5)
    fig.suptitle("Inference-time knock-outs relative to the trained full model "
                 "(NIST test, 95% bootstrap CI over spectra; values beyond the axis printed)",
                 fontsize=6.5, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, path)


def fig_candidate(measures, losn, acts, wn, P, path):
    """Compact candidate (e.g. Fig. 1 B-D): layer importance, per-patch share, LOSN weights."""
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 1.85), gridspec_kw=dict(width_ratios=[0.9, 1.6, 1.1]))
    L = measures[0][1].shape[1]
    ax = axes[0]
    for s_, (name, v, W) in enumerate(measures):
        phi = shapley(v, W).mean(0)
        x = np.arange(1, L + 1) + (s_ - (len(measures) - 1) / 2) * 0.35
        ax.bar(x, phi, width=0.33, color=PALETTE[s_], label=name.split(" ")[0])
    ax.axhline(1 / L, color="#666666", lw=0.7, ls=":")
    ax.set_xticks(range(1, L + 1), [f"L{k}" for k in range(1, L + 1)])
    ax.set_ylabel("weight $\\phi_\\ell$ (Shapley)")
    ax.legend(frameon=False, fontsize=5.5)
    ax.set_title("(B) encoder-layer weights", loc="left")
    ax = axes[1]
    share = np.mean([a["share"] for _, a in acts], 0)
    T = share.shape[0]
    e = _patch_edges(wn, P, T)
    lim2 = np.abs(share - 1 / L).max()
    im = ax.pcolormesh(e, np.arange(L + 1) + 0.5, (share - 1 / L).T, cmap=DIV, vmin=-lim2, vmax=lim2)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("share − 1/L", fontsize=5.5)
    cb.ax.tick_params(labelsize=5)
    ax.set_xlim(e[-1], e[0])
    ax.set_yticks(range(1, L + 1), [f"L{k}" for k in range(1, L + 1)])
    ax.set_xlabel("wavenumber (cm$^{-1}$)")
    ax.set_title("(C) layer share of fused memory per patch", loc="left")
    ax = axes[2]
    wm = np.mean([x[1] for x in losn], 0)
    for i in range(wm.shape[0]):
        ax.plot(range(1, wm.shape[1] + 1), wm[i], marker="o", ms=2.5, lw=1.2, color=PALETTE[i],
                label=f"decoder layer {i + 1}")
    ax.axhline(1, color="#666666", lw=0.7, ls=":")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("rank slot (by ‖FFN$_e$(x)‖)")
    ax.set_ylabel("$w_k$")
    ax.legend(frameon=False, fontsize=5, loc="center right")
    ax.set_title("(D) MoE-LOSN rank weights", loc="left")
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queue", help="queue job prefix, e.g. nist:full (every finished seed)")
    p.add_argument("--ckpt", action="append", default=[], help="NAME=path/to/best-model.ckpt")
    p.add_argument("--queue-state", default=QUEUE_STATE)
    p.add_argument("--cache-dir", default=os.path.expanduser("~/.cache/matformer"))
    p.add_argument("--app-root", default=os.path.expanduser("~/.cache/matformer/app"))
    p.add_argument("--split", default="nist_random")
    p.add_argument("--fetch", action="store_true", help="copy missing checkpoints/data from a worker pod")
    p.add_argument("--pod", help="worker pod for --fetch (default: first Ray worker)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    os.nice(15)
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    runs = resolve_checkpoints(args)
    ensure_app_root(args)
    batches, wn, P = load_test_data(args.app_root, args.split)
    mean_spec = torch.cat([b[0] for b in batches]).mean(0).numpy()
    print(f"[data] {sum(len(b[0]) for b in batches)} test spectra, {len(wn)} points, patch {P}")

    measures, losn, acts, ko_rows, summary = [], [], [], [], {}
    for name, path in runs:
        print(f"[model] {name}: {path}")
        m = load_model(path, args.app_root)
        v, W = mobius(m)
        measures.append((name, v, W))
        blocks = moe_blocks(m)
        w = np.stack([b.losn_weights.detach().numpy() for b in blocks])
        b_ = np.array([float(b.bias.detach()) for b in blocks])
        losn.append((name, w, b_))
        a = collect(m, batches)
        acts.append((name, a))
        base = teacher_forced(m, batches)
        res = {}
        for cond in KNOCKOUTS:
            with knockout(m, cond):
                out = base if cond == "full model" else teacher_forced(m, batches)
            res[cond] = {k: float(x.mean()) for k, x in zip(["token_acc", "seq_acc", "nll"], out)}
            for k, xa, xb in zip(["token_acc", "seq_acc", "nll"], base, out):
                d, lo, hi = paired_ci(xa, xb, args.n_boot)
                ko_rows.append(dict(run=name, condition=cond, metric=k, value=float(xb.mean()),
                                    delta=d, lo=lo, hi=hi))
        phi = shapley(v, W)
        summary[name] = dict(
            checkpoint=path, shapley_mean=phi.mean(0).round(4).tolist(),
            singleton_mean=v.mean(0).round(4).tolist(),
            pair_sum_mean=float(np.triu(W, 1).sum((1, 2)).mean()),
            pair_abs_sum_mean=float(np.abs(np.triu(W, 1)).sum((1, 2)).mean()), pair_abs_sum_init=INIT_PAIR_ABS,
            pair_frac_mean=float(a["pair_frac"].mean()), losn_w=w.round(4).tolist(), losn_b=b_.round(4).tolist(),
            moe_norm_gap=[g.round(4).tolist() for g in a["gap"]], moe_slot_mi_bits=a["slot_mi"].round(4).tolist(),
            minwin_max_dev=float(np.abs(a["minwin"] - 0.5)[~np.eye(len(a["minwin"]), dtype=bool)].max()),
            cka_fused=a["cka"].loc["fused"].round(4).to_dict(), teacher_forced=res)
        pd.DataFrame(phi, columns=[f"L{k + 1}" for k in range(phi.shape[1])]).to_csv(
            os.path.join(args.out, f"shapley_{_slug(name)}.csv"), index_label="group")
        pd.DataFrame(a["share"], columns=[f"L{k + 1}" for k in range(phi.shape[1])]).assign(
            pair_frac=a["pair_frac"]).to_csv(os.path.join(args.out, f"patch_share_{_slug(name)}.csv"),
                                              index_label="patch")
        a["cka"].to_csv(os.path.join(args.out, f"cka_{_slug(name)}.csv"))
        del m

    ko = pd.DataFrame(ko_rows)
    ko.to_csv(os.path.join(args.out, "knockouts.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    fig_measure(measures, os.path.join(args.out, "fig_fusion_measure.pdf"))
    fig_contrib(acts, wn, P, mean_spec, os.path.join(args.out, "fig_fusion_patch_share.pdf"))
    fig_cka(acts, os.path.join(args.out, "fig_fusion_cka.pdf"))
    fig_losn(losn, acts, os.path.join(args.out, "fig_moe_losn.pdf"))
    fig_knockouts(ko, os.path.join(args.out, "fig_knockouts.pdf"))
    fig_candidate(measures, losn, acts, wn, P, os.path.join(args.out, "fig_internals_panel.pdf"))
    print(f"[done] {args.out}")


def _slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


if __name__ == "__main__":
    main()
