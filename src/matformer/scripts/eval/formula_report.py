"""Formula + IR models: where does each modality enter, how is it mixed, and what does the decoder use?

For each checkpoint (formula-encoder models: formula tokens are prepended to the spectrum patches in the
encoder; IR-only checkpoints are accepted for the layer-importance comparison) on a sample of the IBM-MD
test split, teacher forced, CPU only:

  1. modality reliance: change in token accuracy / sequence accuracy / NLL when the formula is shuffled
     across molecules or blanked (all padding), and when the spectrum is shuffled or zeroed;
  2. fusion knock-outs (choquet_id models): last layer only, layer 1 only, uniform mean, drop layer k;
  3. encoder self-attention routing per layer: attention mass from spectrum patches to formula tokens
     and from formula tokens to patches (heads averaged, CLS counted separately);
  4. cross-modal mixing per layer: relative change of the spectrum-patch states when only the formula is
     swapped, and of the formula-token states when only the spectrum is swapped (layer outputs and the
     memory the decoder reads);
  5. fusion contribution share per layer, separately for formula positions and spectrum positions,
     plus the Shapley value of each layer under the learned 2-additive measure;
  6. decoder cross-attention mass on formula tokens / formula padding / spectrum patches, per decoder
     layer and along the SMILES;
  7. gradient x input attribution of the target log-likelihood to the formula-token vs patch inputs.

    uv run python -m matformer.scripts.eval.formula_report \\
        --ckpt "Full+formula=~/.cache/matformer/checkpoints/r9a8a907.ckpt" \\
        --ckpt "Dense+formula=~/.cache/matformer/checkpoints/r188fdd7.ckpt" \\
        --data-path ibm3k/ibm_test3k.parquet --manifest ibm3k/ibm_test3k_manifest.parquet \\
        --out ../revision/model_internals/formula
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import argparse  # noqa: E402
import json  # noqa: E402
from contextlib import contextmanager  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from matformer.evaluation.fragment_plots import DOUBLE, PALETTE, _save  # noqa: E402
from matformer.scripts.eval.fusion_report import CONF_DIR, mobius, paired_ci, shapley  # noqa: E402

torch.set_grad_enabled(False)


# ---------------------------------------------------------------------------------------------
# data / model
# ---------------------------------------------------------------------------------------------

def repad_formula(batches, length):
    """Re-pad the formula tokens to `length` (the padded length the checkpoint was trained with: the
    position of every spectrum patch after the formula depends on it). Real tokens must fit."""
    out = []
    for s, t, f in batches:
        n_real = int((f != 0).sum(1).max())
        if n_real > length:
            raise ValueError(f"formula with {n_real} tokens does not fit --formula-len {length}")
        f = torch.nn.functional.pad(f, (0, max(0, length - f.size(1))))[:, :length]
        out.append((s, t, f))
    return out


def load_data(app_root, data_path, manifest, bs=64):
    import matformer.main  # noqa: F401  (registers resolvers)
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(config_name="config", overrides=[
            "data=ibm_md", f"paths.project_root={app_root}", "data.n_cpus=0", "data.augmentations=[]",
            "data.use_cache=false", f"data.data_path={data_path}", f"data.split_manifest={manifest}"])
    dm = instantiate(cfg.data, data_ref=pd.read_parquet(cfg.data.data_path))
    dm.setup("test")
    dl = dm.test_dataloader()
    loader = torch.utils.data.DataLoader(dl.dataset, batch_size=bs, shuffle=False, num_workers=0,
                                         collate_fn=dl.collate_fn)
    batches = [(b[0], b[1], b[2]) for b in loader]
    return batches


def load_model(path, app_root):
    from matformer.models.transformer_vit import SmilesViT
    tok = {"_target_": "transformers.AutoTokenizer.from_pretrained",
           "pretrained_model_name_or_path": f"{app_root}/data/smiles_ir/ma_tokenizer"}
    m = SmilesViT.load_from_checkpoint(path, map_location="cpu", tokenizer=tok, strict=True)
    m.eval()
    return m


def has_formula(m):
    return bool(m.formula_encoder) and m.formula_embedding is not None


def has_fusion(m):
    return getattr(m, "encoder_fusion", None) is not None


def run(m, spec, tgt, formula):
    return m(spec, tgt[:, :-1], formula=formula if has_formula(m) else None)


# ---------------------------------------------------------------------------------------------
# 1./2. teacher-forced reliance tests
# ---------------------------------------------------------------------------------------------

def _pad_id(m):
    return m.formula_embedding.embedding.padding_idx if has_formula(m) else 0


def perturb(cond, spec, formula, pad):
    if cond == "formula shuffled":
        return spec, torch.roll(formula, 1, 0)
    if cond == "formula blanked":
        return spec, torch.full_like(formula, pad)
    if cond == "spectrum shuffled":
        return torch.roll(spec, 1, 0), formula
    if cond == "spectrum zeroed":
        return torch.zeros_like(spec), formula
    return spec, formula


@contextmanager
def fusion_ko(m, name):
    if not name.startswith("fusion:"):
        yield
        return
    fu = m.encoder_fusion
    agg = fu.aggregator
    saved_fwd, saved_caps = fu.forward, agg.get_mobius_capacities
    try:
        if name == "fusion: last layer only":
            fu.forward = lambda x: x[:, -1]
        elif name == "fusion: layer 1 only":
            fu.forward = lambda x: x[:, 0]
        elif name == "fusion: uniform mean":
            fu.forward = lambda x: x.mean(1)
        elif name.startswith("fusion: drop L"):
            k = int(name.rsplit("L", 1)[1]) - 1

            def caps():
                v, w = saved_caps()
                keep = torch.ones_like(v)
                keep[:, k] = 0
                w = w * keep[:, agg.i_idx] * keep[:, agg.j_idx]
                v = v * keep
                Z = v.sum(1, keepdim=True) + w.sum(1, keepdim=True)
                return v / Z, w / Z
            agg.get_mobius_capacities = caps
        else:
            raise ValueError(name)
        yield
    finally:
        fu.forward = saved_fwd
        agg.get_mobius_capacities = saved_caps


def teacher_forced(m, batches, cond="intact", pad_id=0):
    acc, seq, nll = [], [], []
    fpad = _pad_id(m)
    with fusion_ko(m, cond):
        for spec, tgt, formula in batches:
            s, f = perturb(cond, spec, formula, fpad)
            logits = run(m, s, tgt, f)[0].float()
            lab = tgt[:, 1:]
            mask = lab != pad_id
            right = (logits.argmax(-1) == lab) & mask
            lp = torch.log_softmax(logits, -1).gather(-1, lab.unsqueeze(-1)).squeeze(-1)
            n = mask.sum(1).clamp_min(1)
            acc.append((right.sum(1) / n).numpy())
            seq.append((right.sum(1) == mask.sum(1)).float().numpy())
            nll.append((-(lp * mask).sum(1) / n).numpy())
    return np.concatenate(acc), np.concatenate(seq), np.concatenate(nll)


# ---------------------------------------------------------------------------------------------
# 3./4./5./6. one instrumented pass (+ two perturbed passes for mixing)
# ---------------------------------------------------------------------------------------------

class Probe:
    """Hooks: encoder layer outputs, encoder self-attention weights, fusion input/output."""

    def __init__(self, m):
        self.m = m
        self.layer_out, self.enc_attn, self.fuse = [], [], {}
        self.hooks = []
        for layer in m.transformer_encoder.layers:
            self.hooks.append(layer.register_forward_hook(lambda mod, i, o: self.layer_out.append(o)))
            attn = layer.self_attn.attn            # RoPEMultiheadAttention
            orig = attn.forward

            def fwd(x, *a, _orig=orig, **k):
                k["export_weights"] = True
                res, w = _orig(x, *a, **k)
                self.enc_attn.append(w.mean(1))    # heads averaged: [B, Lq, Lk]
                return res
            attn.forward = fwd
            self.hooks.append((attn, orig))
        if has_fusion(m):
            self.hooks.append(m.encoder_fusion.register_forward_hook(
                lambda mod, i, o: self.fuse.update(x=i[0], y=o)))
        for l in m.transformer_decoder.layers:
            l.need_weights = True

    def reset(self):
        self.layer_out.clear()
        self.enc_attn.clear()
        self.fuse.clear()

    def close(self):
        for h in self.hooks:
            if isinstance(h, tuple):
                h[0].forward = h[1]
            else:
                h.remove()
        for l in self.m.transformer_decoder.layers:
            l.need_weights = False
            l.last_attn_weights = None


def _rel_change(a, b, mask):
    """mean over (sample, position in mask) of ||a - b|| / ||a||; mask [B, T] bool."""
    r = (a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-8)
    w = mask.float()
    return float((r * w).sum() / w.sum().clamp_min(1)), float(w.sum())


def formula_categories(m):
    """formula token id -> element symbol ('C', 'H', 'N', ...) or the special token name."""
    import re
    from transformers import AutoTokenizer
    path = getattr(m, "_formula_tokenizer_path", None)
    tok = AutoTokenizer.from_pretrained(path)
    out = {}
    for t, i in tok.get_vocab().items():
        if t.startswith("<"):
            out[i] = t.strip("<>")
        else:
            mm = re.match(r"([A-Z][a-z]?)", t)
            out[i] = mm.group(1) if mm else "other"
    return out


def position_sweep(m, batches, lengths):
    """Teacher-forced token accuracy when the formula is re-padded to each length (shifts every
    spectrum patch's RoPE position relative to the formula tokens)."""
    out = {}
    for L in lengths:
        try:
            bb = repad_formula(batches, L)
        except ValueError:
            continue
        out[int(L)] = float(teacher_forced(m, bb)[0].mean())
    return out


def instrumented(m, batches, pad_id=0, n_pos_bins=10):
    fm = has_formula(m)
    fpad = _pad_id(m)
    P = Probe(m)
    L = len(m.transformer_encoder.layers)
    n_dec = len(m.transformer_decoder.layers)
    acc = dict(attn_p2f=np.zeros(L), attn_f2p=np.zeros(L), attn_p2cls=np.zeros(L), attn_f2f=np.zeros(L),
               mix_spec=np.zeros(L + 1), mix_form=np.zeros(L + 1),
               xattn=np.zeros((n_dec, 3)), xattn_pos=np.zeros((n_dec, n_pos_bins)), xattn_pos_n=np.zeros(n_pos_bins),
               share_spec=None, share_form=None, slot_form={}, slot_patch=None)
    cat_of = formula_categories(m) if fm else {}
    nb = 0
    ws_spec = ws_form = 0.0
    try:
        for spec, tgt, formula in batches:
            nb += 1
            F = formula.size(1) if fm else 0
            real_f = (formula != fpad) if fm else torch.zeros(spec.size(0), 0, dtype=torch.bool)
            # --- intact pass -------------------------------------------------------------------
            P.reset()
            out = run(m, spec, tgt, formula)
            memory = out[2]
            H = [h for h in P.layer_out]                     # each [B, 1+F+P, D] (CLS first)
            A = [a for a in P.enc_attn]                       # each [B, 1+F+P, 1+F+P]
            T = H[0].size(1)
            c0 = 1 if getattr(m, "use_cls_token", False) else 0      # CLS (if any) comes first
            pos = torch.arange(T)
            is_spec = pos >= c0 + F
            B = spec.size(0)
            fmask_full = torch.zeros(B, T, dtype=torch.bool)
            if fm:
                fmask_full[:, c0:c0 + F] = real_f
            smask_full = is_spec.expand(B, T)
            for k, a in enumerate(A):
                # rows: queries; restrict to spectrum-patch queries / real formula queries
                a_sp = a[:, is_spec]                          # [B, P, T]
                acc["attn_p2f"][k] += float((a_sp[..., c0:c0 + F] * fmask_full[:, None, c0:c0 + F]).sum(-1).mean()) if fm else 0.0
                acc["attn_p2cls"][k] += float(a_sp[..., 0].mean()) if c0 else 0.0
                if fm:
                    a_f = a[:, c0:c0 + F]                      # [B, F, T]
                    w = real_f.float()
                    to_p = a_f[..., is_spec].sum(-1)
                    to_f = (a_f[..., c0:c0 + F] * fmask_full[:, None, c0:c0 + F]).sum(-1)
                    acc["attn_f2p"][k] += float((to_p * w).sum() / w.sum())
                    acc["attn_f2f"][k] += float((to_f * w).sum() / w.sum())
            # decoder cross-attention: memory layout [F formula | P patches (| evidence)]
            lab = tgt[:, 1:]
            tmask = (lab != pad_id).float()                    # [B, Tt]
            lens = tmask.sum(1, keepdim=True)
            relpos = (torch.arange(lab.size(1))[None].float() / lens.clamp_min(1)).clamp(max=0.999)
            bins = (relpos * n_pos_bins).long()
            for d, layer in enumerate(m.transformer_decoder.layers):
                w = layer.last_attn_weights                    # [B, Tt, M]
                if w is None:
                    continue
                if fm:
                    on_f = (w[..., :F] * real_f[:, None, :].float()).sum(-1)
                    on_pad = (w[..., :F] * (~real_f)[:, None, :].float()).sum(-1)
                else:
                    on_f = on_pad = torch.zeros_like(w[..., 0])
                on_s = w[..., F:].sum(-1)
                for c, v in enumerate((on_f, on_pad, on_s)):
                    acc["xattn"][d, c] += float((v * tmask).sum() / tmask.sum())
                # per memory slot (layers summed; divided by n_dec at the end): formula slots by element
                # category of the token in them, spectrum patches by index
                wt = (w * tmask[..., None]).sum(1) / tmask.sum(1, keepdim=True).clamp_min(1)   # [B, M]
                sp_ = wt[:, F:].mean(0).numpy()
                acc["slot_patch"] = sp_ if acc["slot_patch"] is None else acc["slot_patch"] + sp_
                if fm:
                    for tid in formula.unique().tolist():
                        c = cat_of.get(tid, "other")
                        acc["slot_form"][c] = acc["slot_form"].get(c, 0.0) + float((wt[:, :F] * (formula == tid)).sum(1).mean())
                for bi in range(n_pos_bins):
                    sel = (bins == bi).float() * tmask
                    acc["xattn_pos"][d, bi] += float((on_f * sel).sum())
                    if d == 0:
                        acc["xattn_pos_n"][bi] += float(sel.sum())
            # fusion share per position type
            if has_fusion(m):
                x, y = P.fuse["x"].transpose(1, 2), P.fuse["y"]   # x [B, T', L, D], positions without CLS
                v, W = mobius(m)
                G = v.shape[0]
                vt, Wt = torch.tensor(v, dtype=torch.float32), torch.tensor(W, dtype=torch.float32)
                Bx, Tp, Lx, D = x.shape
                xg = x.reshape(Bx, Tp, Lx, G, D // G).permute(0, 1, 3, 4, 2)
                mins = torch.minimum(xg.unsqueeze(-1), xg.unsqueeze(-2))
                contrib = (xg * vt[None, None, :, None, :] + 0.5 * (mins * Wt[None, None, :, None]).sum(-1))
                contrib = contrib.permute(0, 1, 4, 2, 3).reshape(Bx, Tp, Lx, D)
                share = (contrib * y.unsqueeze(2)).sum(-1) / (y * y).sum(-1, keepdim=True).clamp_min(1e-12)
                sp = share[:, F:].mean((0, 1)).numpy() * B
                acc["share_spec"] = sp if acc["share_spec"] is None else acc["share_spec"] + sp
                ws_spec += B
                if fm:
                    wf = real_f.float()
                    sf = ((share[:, :F] * wf[..., None]).sum((0, 1)) / wf.sum()).numpy() * B
                    acc["share_form"] = sf if acc["share_form"] is None else acc["share_form"] + sf
                    ws_form += B
            # --- mixing: formula swapped (spectrum stream) / spectrum swapped (formula stream) -----
            if fm:
                P.reset()
                out_f = run(m, spec, tgt, torch.roll(formula, 1, 0))
                Hf = list(P.layer_out)
                P.reset()
                out_s = run(m, torch.roll(spec, 1, 0), tgt, formula)
                Hs = list(P.layer_out)
                for k in range(L):
                    acc["mix_spec"][k] += _rel_change(H[k], Hf[k], smask_full)[0]
                    acc["mix_form"][k] += _rel_change(H[k], Hs[k], fmask_full)[0]
                # the decoder's memory (fused, or last layer)
                Mi, Mf, Ms = memory, out_f[2], out_s[2]
                Tm = Mi.size(1)
                sm = torch.zeros(B, Tm, dtype=torch.bool)
                sm[:, F:F + smask_full[:, c0 + F:].size(1)] = True
                fmm = torch.zeros(B, Tm, dtype=torch.bool)
                fmm[:, :F] = real_f
                acc["mix_spec"][L] += _rel_change(Mi, Mf, sm)[0]
                acc["mix_form"][L] += _rel_change(Mi, Ms, fmm)[0]
    finally:
        P.close()
    res = {k: (v / nb if isinstance(v, np.ndarray) and k not in ("xattn_pos", "xattn_pos_n", "share_spec", "share_form")
               else v) for k, v in acc.items()}
    res["xattn_pos"] = acc["xattn_pos"] / np.maximum(acc["xattn_pos_n"][None], 1)
    if acc["share_spec"] is not None:
        res["share_spec"] = acc["share_spec"] / ws_spec
    if acc["share_form"] is not None:
        res["share_form"] = acc["share_form"] / ws_form
    del res["xattn_pos_n"]
    res["slot_patch"] = acc["slot_patch"] / (nb * n_dec)
    res["slot_form"] = {k: v / (nb * n_dec) for k, v in acc["slot_form"].items()}
    return res


# ---------------------------------------------------------------------------------------------
# 7. gradient x input
# ---------------------------------------------------------------------------------------------

def grad_x_input(m, batches, n_max=512, pad_id=0):
    if not has_formula(m):
        return None
    fpad = _pad_id(m)
    cap = {}
    def keep(key):
        def hook(mod, i, o):
            o.retain_grad()
            cap[key] = o
        return hook
    h1 = m.formula_embedding.register_forward_hook(keep("f"))
    h2 = m.patch_embedding.register_forward_hook(keep("p"))
    shares, per_tok = [], []
    seen = 0
    try:
        with torch.enable_grad():
            for spec, tgt, formula in batches:
                if seen >= n_max:
                    break
                m.zero_grad(set_to_none=True)
                logits = run(m, spec, tgt, formula)[0].float()
                lab = tgt[:, 1:]
                mask = lab != pad_id
                lp = torch.log_softmax(logits, -1).gather(-1, lab.unsqueeze(-1)).squeeze(-1)
                (lp * mask).sum().backward()
                af = (cap["f"].grad * cap["f"]).sum(-1).abs().detach()        # [B, F]
                af = af * (formula != fpad).float()
                ap = (cap["p"].grad * cap["p"]).sum(-1).abs().detach()        # [B, P]
                tot = af.sum(1) + ap.sum(1)
                shares.append((af.sum(1) / tot.clamp_min(1e-12)).numpy())
                per_tok.append((af.sum(1) / (formula != fpad).sum(1).clamp_min(1) /
                                (ap.mean(1).clamp_min(1e-12))).numpy())
                seen += spec.size(0)
    finally:
        h1.remove()
        h2.remove()
    return dict(formula_share=np.concatenate(shares), per_token_ratio=np.concatenate(per_tok))


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------

CONDS = ["formula shuffled", "formula blanked", "spectrum shuffled", "spectrum zeroed"]
FUSION_KO = ["fusion: uniform mean", "fusion: layer 1 only", "fusion: last layer only"]
WN0, WN_STEP = 400.0, 2.0      # cm-1 of the first point and per point (1725 points, 400-3850 cm-1)


def _colors(names):
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}


def _style(ax):
    ax.grid(color="0.92", lw=0.5)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _legend_below(fig, axs, ncol=4, extra=()):
    """Model legend in one row under the panels; line-style key (extra) in a second row."""
    from matplotlib.lines import Line2D
    h, l = [], []
    for a in np.atleast_1d(axs).ravel():
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    y = 0.05 if extra else -0.02
    fig.legend(h, l, loc="lower center", ncol=max(len(h), 1), fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.5, y))
    if extra:
        eh = [Line2D([], [], color="0.3", ls=ls, marker=mk, ms=3, lw=1.0) for ls, mk, _ in extra]
        fig.legend(eh, [lab for *_, lab in extra], loc="lower center", ncol=len(eh), fontsize=6.5,
                   frameon=False, bbox_to_anchor=(0.5, -0.02))


def fig_reliance(S, path):
    """(a) modality perturbations, (b) fusion knock-outs: change in token accuracy, 95% CI."""
    names = list(S)
    col = _colors(names)
    fus = [n for n in names if S[n]["fusion"]]
    L = max((len(S[n]["shapley"]) for n in fus), default=0)
    panels = [("(a) modality perturbations", CONDS),
              ("(b) fusion knock-outs", FUSION_KO + [f"fusion: drop L{k}" for k in range(1, L + 1)])]
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE, 2.9), gridspec_kw=dict(width_ratios=[1, 1.25]))
    for ax, (title, conds) in zip(axs, panels):
        rows = [c for c in conds if any(c in S[n]["reliance"] for n in names)]
        present = [n for n in names if any(c in S[n]["reliance"] for c in rows)]
        h = 0.8 / max(len(present), 1)
        for i, n in enumerate(present):
            ys, xs, err = [], [], [[], []]
            for j, c in enumerate(rows):
                if c not in S[n]["reliance"]:
                    continue
                d, lo, hi = S[n]["reliance"][c]["tok_acc"]
                ys.append(j + (i - (len(present) - 1) / 2) * h)
                xs.append(100 * d)
                err[0].append(100 * (d - lo))
                err[1].append(100 * (hi - d))
            ax.barh(ys, xs, height=h * 0.88, color=col[n], label=n, xerr=err, error_kw=dict(lw=0.6))
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r.replace("fusion: ", "") for r in rows], fontsize=7)
        ax.invert_yaxis()
        ax.axvline(0, color="0.3", lw=0.6)
        ax.set_xlabel("change in token accuracy (pp)", fontsize=7)
        ax.set_title(title, fontsize=8, loc="left")
        _style(ax)
    _legend_below(fig, axs)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, path)


def fig_layers(S, path):
    """(a) encoder attention across modalities, (b) cross-modal mixing, (c) fusion layer importance."""
    names = list(S)
    col = _colors(names)
    fm = [n for n in names if S[n]["formula"]]
    fus = [n for n in names if S[n]["fusion"]]
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.5))
    for n in fm:
        r = S[n]["instrumented"]
        L = len(r["attn_p2f"])
        x = np.arange(1, L + 1)
        axs[0].plot(x, 100 * np.array(r["attn_p2f"]), "-o", ms=3, lw=1.4, color=col[n], label=n)
        axs[0].plot(x, 100 * np.array(r["attn_f2p"]), "--s", ms=3, lw=1.0, color=col[n])
        xm = np.arange(1, L + 2)
        axs[1].plot(xm, 100 * np.array(r["mix_spec"]), "-o", ms=3, lw=1.4, color=col[n])
        axs[1].plot(xm, 100 * np.array(r["mix_form"]), "--s", ms=3, lw=1.0, color=col[n])
    axs[0].set_title("(a) encoder cross-modal attention", fontsize=8, loc="left")
    axs[0].set_xlabel("encoder layer", fontsize=7)
    axs[0].set_ylabel("attention mass (%)", fontsize=7)
    L = max(len(S[n]["instrumented"]["attn_p2f"]) for n in fm) if fm else 6
    axs[1].set_xticks(range(1, L + 2))
    axs[1].set_xticklabels([*map(str, range(1, L + 1)), "mem"])
    axs[1].set_title("(b) cross-modal mixing", fontsize=8, loc="left")
    axs[1].set_xlabel("encoder layer (mem: what the decoder reads)", fontsize=7)
    axs[1].set_ylabel("relative change of states (%)", fontsize=7)
    w = 0.8 / max(len(fus), 1)
    for i, n in enumerate(fus):
        sh = np.array(S[n]["shapley"])
        x = np.arange(1, len(sh) + 1)
        axs[2].bar(x + (i - (len(fus) - 1) / 2) * w, sh, width=w * 0.9, color=col[n], label=n)
        r = S[n]["instrumented"]
        if r.get("share_form") is not None:
            axs[2].plot(x, r["share_form"], "--s", ms=2.5, lw=0.9, color="0.15")
            axs[2].plot(x, r["share_spec"], "-o", ms=2.5, lw=0.9, color="0.15")
    axs[2].set_title("(c) fusion layer weights", fontsize=8, loc="left")
    axs[2].set_xlabel("encoder layer", fontsize=7)
    axs[2].set_ylabel("Shapley value / share", fontsize=7)
    for a in axs:
        _style(a)
    _legend_below(fig, axs, ncol=3, extra=[
        ("-", "o", "patch→formula | patches, formula swapped | share at patches"),
        ("--", "s", "formula→patch | formula, spectrum swapped | share at formula")])
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save(fig, path)


def fig_decoder(S, path):
    """(a) cross-attention on formula per decoder layer, (b) along the SMILES, (c) where in memory,
    (d) grad x input formula share."""
    names = list(S)
    col = _colors(names)
    fm = [n for n in names if S[n]["formula"]]
    fig = plt.figure(figsize=(DOUBLE, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    a0, a1, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    a2 = fig.add_subplot(gs[1, :])
    for n in fm:
        r = S[n]["instrumented"]
        xa = np.array(r["xattn"])
        d = np.arange(1, xa.shape[0] + 1)
        a0.plot(d, 100 * xa[:, 0], "-o", ms=3, lw=1.4, color=col[n], label=n)
        a0.plot(d, 100 * xa[:, 1], ":^", ms=3, lw=1.0, color=col[n])
        xp = np.array(r["xattn_pos"])
        xc = (np.arange(xp.shape[1]) + 0.5) / xp.shape[1]
        a1.plot(xc, 100 * xp.mean(0), "-o", ms=3, lw=1.4, color=col[n])
        g = S[n].get("grad_x_input")
        if g is not None:
            a3.hist(100 * np.array(g["formula_share"]), bins=25, range=(0, 60), histtype="step", lw=1.4,
                    color=col[n])
            a3.axvline(100 * g["formula_share_median"], color=col[n], lw=0.8, ls="--")
    a0.set_title("(a) decoder → formula", fontsize=8, loc="left")
    a0.set_xlabel("decoder layer", fontsize=7)
    a0.set_ylabel("cross-attention mass (%)", fontsize=7)
    a1.set_title("(b) along the SMILES", fontsize=8, loc="left")
    a1.set_xlabel("relative position in SMILES", fontsize=7)
    a1.set_ylabel("mass on formula tokens (%)", fontsize=7)
    a3.set_title("(d) grad × input, formula share", fontsize=8, loc="left")
    a3.set_xlabel("formula share (%)  (dashed: median)", fontsize=7)
    a3.set_ylabel("molecules", fontsize=7)
    # (c) memory slots: formula categories then the spectrum patches by wavenumber
    cats = []
    for n in fm:
        for c in S[n]["instrumented"]["slot_form"]:
            if c not in cats:
                cats.append(c)
    order = [c for c in ("bos", "C", "H", "N", "O", "S", "F", "Cl", "Br", "I", "P", "eos", "pad") if c in cats]
    order += [c for c in cats if c not in order]
    P = len(S[fm[0]]["instrumented"]["slot_patch"]) if fm else 0
    ps = 75
    labels = order + [f"{int(WN0 + (k * ps + ps / 2) * WN_STEP)}" for k in range(P)]
    w = 0.8 / max(len(fm), 1)
    for i, n in enumerate(fm):
        r = S[n]["instrumented"]
        vals = [r["slot_form"].get(c, 0.0) for c in order] + list(r["slot_patch"])
        a2.bar(np.arange(len(vals)) + (i - (len(fm) - 1) / 2) * w, 100 * np.array(vals), width=w * 0.9,
               color=col[n])
    a2.axvline(len(order) - 0.5, color="0.4", lw=0.8)
    a2.set_xticks(range(len(labels)))
    a2.set_xticklabels(labels, rotation=90, fontsize=6)
    a2.set_ylabel("cross-attention mass (%)", fontsize=7)
    a2.set_title("(c) where the decoder looks: formula tokens by element | spectrum patches by centre "
                 "wavenumber (cm$^{-1}$), decoder layers averaged", fontsize=8, loc="left")
    for a in (a0, a1, a2, a3):
        _style(a)
    _legend_below(fig, [a0], extra=[("-", "o", "(a) formula tokens"), (":", "^", "(a) formula padding")])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, path)


def fig_positions(S, path):
    names = [n for n in S if S[n].get("position_sweep")]
    if not names:
        return
    col = _colors(list(S))
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for n in names:
        ps = {int(k): v for k, v in S[n]["position_sweep"].items()}
        ks = sorted(ps)
        ax.plot(ks, [100 * ps[k] for k in ks], "-o", ms=3, lw=1.4, color=col[n], label=n)
    tl = S[names[0]].get("formula_len")
    if tl:
        ax.axvline(tl, color="0.4", lw=0.8, ls="--")
        ax.text(tl, ax.get_ylim()[0], f" trained at {tl}", fontsize=6, color="0.3", va="bottom")
    ax.set_xlabel("padded formula length at test time", fontsize=7)
    ax.set_ylabel("token accuracy (%)", fontsize=7)
    ax.set_title("formula padding sets the patch positions", fontsize=8, loc="left")
    ax.legend(fontsize=6, frameon=False)
    _style(ax)
    fig.tight_layout()
    _save(fig, path)


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.round(5).tolist()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def plot_all(S, out):
    fig_reliance(S, os.path.join(out, "fig_formula_reliance.pdf"))
    fig_layers(S, os.path.join(out, "fig_formula_layers.pdf"))
    fig_decoder(S, os.path.join(out, "fig_formula_decoder.pdf"))
    fig_positions(S, os.path.join(out, "fig_formula_positions.pdf"))


# ---------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[], help="NAME=path")
    ap.add_argument("--app-root", default=os.path.expanduser("~/.cache/matformer/app"))
    ap.add_argument("--data-path")
    ap.add_argument("--manifest")
    ap.add_argument("--n", type=int, default=3000, help="max test molecules")
    ap.add_argument("--n-grad", type=int, default=512)
    ap.add_argument("--n-sweep", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--formula-len", type=int, default=None,
                    help="re-pad formulas to this length (the IBM-MD pretrains were trained at 12: legacy cache)")
    ap.add_argument("--replot", action="store_true", help="redraw the figures from <out>/summary.json")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, "summary.json")
    if args.replot:
        plot_all(json.load(open(js)), args.out)
        return
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    batches = load_data(args.app_root, os.path.abspath(args.data_path), os.path.abspath(args.manifest))
    keep, n = [], 0
    for b in batches:
        if n >= args.n:
            break
        keep.append(b)
        n += b[0].size(0)
    batches = keep
    if args.formula_len:
        batches = repad_formula(batches, args.formula_len)
    print(f"[data] {n} molecules, formula len {batches[0][2].size(1)}, spectrum {tuple(batches[0][0].shape[1:])}",
          flush=True)
    sweep_b, k = [], 0
    for b in batches:
        if k >= args.n_sweep:
            break
        sweep_b.append(b)
        k += b[0].size(0)

    summary = {}
    for spec_ in args.ckpt:
        name, path = spec_.split("=", 1)
        m = load_model(os.path.expanduser(path), args.app_root)
        m._formula_tokenizer_path = f"{args.app_root}/data/smiles_ir/form_tokenizer_sim"
        fm, fu = has_formula(m), has_fusion(m)
        print(f"[{name}] formula={fm} fusion={fu}", flush=True)
        conds = ["full model"] + (CONDS if fm else ["spectrum shuffled", "spectrum zeroed"])
        if fu:
            L = len(m.transformer_encoder.layers)
            conds += FUSION_KO + [f"fusion: drop L{k}" for k in range(1, L + 1)]
        tf = {}
        for c in conds:
            tf[c] = teacher_forced(m, batches, c)
            print(f"  {c:26s} tok {100 * tf[c][0].mean():6.2f}  seq {100 * tf[c][1].mean():6.2f}  "
                  f"nll {tf[c][2].mean():.3f}", flush=True)
        base = tf["full model"]
        S = {"checkpoint": path, "formula": fm, "fusion": fu, "formula_len": args.formula_len,
             "intact": {"tok_acc": float(base[0].mean()), "seq_acc": float(base[1].mean()),
                        "nll": float(base[2].mean())},
             "reliance": {c: {"tok_acc": paired_ci(base[0], tf[c][0]), "seq_acc": paired_ci(base[1], tf[c][1]),
                              "nll": paired_ci(base[2], tf[c][2])} for c in conds if c != "full model"}}
        if fu:
            v, W = mobius(m)
            S["shapley"] = shapley(v, W).mean(0)
            S["pair_abs_sum"] = float(np.abs(W).sum((1, 2)).mean() / 2)
        r = instrumented(m, batches)
        S["instrumented"] = r
        print(f"  attn patch->formula {np.round(100 * r['attn_p2f'], 1)}  formula->patch "
              f"{np.round(100 * r['attn_f2p'], 1)}", flush=True)
        print(f"  mixing patches|formula swap {np.round(100 * r['mix_spec'], 1)}  formula|spec swap "
              f"{np.round(100 * r['mix_form'], 1)}", flush=True)
        print(f"  dec xattn [formula, pad, patches] per layer {np.round(100 * r['xattn'], 1).tolist()}", flush=True)
        if fu:
            print(f"  shapley {np.round(S['shapley'], 3)}  share patches {np.round(r.get('share_spec'), 3)}  "
                  f"share formula {None if r.get('share_form') is None else np.round(r['share_form'], 3)}", flush=True)
        if fm:
            g = grad_x_input(m, batches, args.n_grad)
            S["grad_x_input"] = {"formula_share": g["formula_share"],
                                 "formula_share_median": float(np.median(g["formula_share"])),
                                 "formula_share_mean": float(g["formula_share"].mean()),
                                 "per_token_ratio_median": float(np.median(g["per_token_ratio"]))}
            print(f"  grad x input: formula share median {100 * S['grad_x_input']['formula_share_median']:.1f}%  "
                  f"per-token formula/patch ratio {S['grad_x_input']['per_token_ratio_median']:.2f}", flush=True)
            S["position_sweep"] = position_sweep(m, sweep_b, range(8, 21))
            print(f"  position sweep {S['position_sweep']}", flush=True)
        summary[name] = _jsonable(S)
        del m
        json.dump(summary, open(js, "w"), indent=1)
    plot_all(summary, args.out)
    print("[done]", args.out, flush=True)


if __name__ == "__main__":
    main()
