"""Beam candidates with re-ranking features for NIST val/test (CPU prototype).

For every molecule: beam search (K beams) on the original spectrum, then per beam
  - beam_score:   length-normalised log-prob from the search (the default ranking)
  - lp_<view>:    teacher-forced summed log-prob of the beam under each spectral view
                  (original, shifted, smoothed) -> test-time augmentation features
  - ntok:         tokens incl. EOS (to length-normalise lp_<view>)
  - coca:         cosine similarity of the CoCa SMILES latent and the spectrum latent
  - key:          molecule identity (InChIKey without stereo; None = invalid)
Output: one parquet row per (split, molecule, beam).

python -m matformer.scripts.eval.rerank_candidates --ckpt ~/.cache/matformer/checkpoints/4gl8zrxh.ckpt \
    --out results/rerank_tta/cands_4gl8zrxh.parquet
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from matformer.inference.generation import generate
from matformer.utils.chem_identity import molecule_key

CONF_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "conf")
VIEWS = {"orig": None, "sh-6": ("shift", -6), "sh-3": ("shift", -3), "sh+3": ("shift", 3), "sh+6": ("shift", 6),
         "sm1.5": ("smooth", 1.5), "sm3": ("smooth", 3.0)}


def load_split(app_root, split_name):
    import matformer.main  # noqa: F401  registers configs / resolvers
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    with initialize_config_dir(config_dir=os.path.abspath(CONF_DIR), version_base=None):
        cfg = compose(config_name="config", overrides=[
            "data=nist", f"paths.project_root={app_root}", "data.n_cpus=0", "data.augmentations=[]",
            "data.use_cache=false", f"data.split_manifest={app_root}/data/smiles_ir/splits/nist_random.parquet"])
    dm = instantiate(cfg.data, data_ref=pd.read_parquet(cfg.data.data_path))
    dm.setup("fit" if split_name == "val" else "test")
    dl = dm.val_dataloader() if split_name == "val" else dm.test_dataloader()
    loader = torch.utils.data.DataLoader(dl.dataset, batch_size=32, shuffle=False, num_workers=0,
                                         collate_fn=dl.collate_fn)
    return [(b[0], b[1]) for b in loader]


def load_model(path, app_root):
    from matformer.models.transformer_vit import SmilesViT
    tok = {"_target_": "transformers.AutoTokenizer.from_pretrained",
           "pretrained_model_name_or_path": f"{app_root}/data/smiles_ir/ma_tokenizer"}
    m = SmilesViT.load_from_checkpoint(path, map_location="cpu", tokenizer=tok, strict=True)
    return m.eval()


def view(spec, how):
    if how is None:
        return spec
    kind, a = how
    if kind == "shift":
        out = torch.roll(spec, a, dims=-1)
        if a > 0:
            out[..., :a] = spec[..., :1]
        else:
            out[..., a:] = spec[..., -1:]
        return out
    r = int(3 * a)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=spec.dtype) / a) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    x = F.pad(spec.view(-1, 1, spec.shape[-1]), (r, r), mode="replicate")
    return F.conv1d(x, k).view_as(spec)


def decode_str(tok, ids):
    return [s.replace(" ", "") for s in tok.batch_decode(ids, skip_special_tokens=True)]


@torch.no_grad()
def tf_logprob(m, seqs, memory, chunk=512):
    """Summed log-prob and token count of each sequence (BOS ... EOS PAD) given memory (row-aligned)."""
    pad = int(m.tokenizer.pad_token_id)
    lps, nts = [], []
    for i in range(0, seqs.shape[0], chunk):
        s, mem = seqs[i:i + chunk], memory[i:i + chunk]
        logits = m.decode(s[:, :-1], mem)[0]
        lp = torch.log_softmax(logits.float(), -1).gather(-1, s[:, 1:].unsqueeze(-1)).squeeze(-1)
        valid = s[:, 1:] != pad
        lps.append((lp * valid).sum(-1))
        nts.append(valid.sum(-1))
    return torch.cat(lps), torch.cat(nts)


@torch.no_grad()
def run(m, batches, split, K, t0):
    tok, rows, mol0 = m.tokenizer, [], 0
    coca = getattr(m, "_coca_enabled", False)
    for bi, (spec, tgt) in enumerate(batches):
        B = spec.shape[0]
        mem = m.encode(spec)
        preds, scores = generate(decode_step_fn=m.decode, memory=mem, tokenizer=tok, do_sample=False,
                                 num_beams=K, max_len=m.decode_max_len, temperature=1.0,
                                 length_penalty_alpha=m.length_penalty_alpha, device="cpu")
        L = preds.shape[-1]
        flat = preds.reshape(B * K, L)
        feats = {}
        for vn, how in VIEWS.items():
            mv = mem if how is None else m.encode(view(spec, how))
            lp, nt = tf_logprob(m, flat, mv.repeat_interleave(K, dim=0))
            feats[f"lp_{vn}"] = lp.view(B, K).numpy()
            feats["ntok"] = nt.view(B, K).numpy()
        if coca:
            s_lat = m._coca_smiles_latent(flat).view(B, K, -1)
            mm = mem[:, getattr(m, "_n_memory_prefix", 0):] if m.coca_spectrum_only else mem
            v_lat = F.normalize(m.coca_spectrum_proj(m.coca_spectrum_pool(mm)), dim=-1)
            feats["coca"] = (s_lat * v_lat.unsqueeze(1)).sum(-1).numpy()
        targets = decode_str(tok, tgt)
        cands = decode_str(tok, flat)
        for b in range(B):
            tkey = molecule_key(targets[b])
            for k in range(K):
                c = cands[b * K + k]
                r = dict(split=split, mol=mol0 + b, target=targets[b], target_key=tkey, beam=k,
                         smiles=c, key=molecule_key(c) if c else None, beam_score=float(scores[b, k]))
                for f, v in feats.items():
                    r[f] = float(v[b, k])
                rows.append(r)
        mol0 += B
        print(f"[{split}] batch {bi + 1}/{len(batches)}  {mol0} mols  {time.time() - t0:.0f}s", flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--app-root", default=os.path.expanduser("~/.cache/matformer/app"))
    ap.add_argument("--beams", type=int, default=20)
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="batches per split (0 = all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    m = load_model(os.path.expanduser(args.ckpt), args.app_root)
    t0, rows = time.time(), []
    for sp in args.splits:
        b = load_split(args.app_root, sp)
        rows += run(m, b[:args.limit] if args.limit else b, sp, args.beams, t0)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        pd.DataFrame(rows).to_parquet(args.out)
    print(f"[done] {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
