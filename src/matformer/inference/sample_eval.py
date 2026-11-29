"""Standalone evaluation of a trained checkpoint on individual CSV spectra.

Driven by ``mode=predict_samples``.  Unlike ``mode=test`` this path needs no
parquet dataset, no ground-truth SMILES and no Ray DataProvider actor: it reads
raw ``wavenumber,value`` CSV files, resamples them onto the wavenumber grid the
checkpoint was trained on, runs the same beam-search inference used by
``mode=test``, and logs a per-sample figure (spectrum + top-K molecule grid) to
a fresh W&B run.
"""

import os
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from hydra.utils import instantiate
from omegaconf import OmegaConf
from rdkit import Chem
from rdkit.Chem import Descriptors, Draw
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


# ----------------------------------------------------------------------
# CSV loading / preprocessing
# ----------------------------------------------------------------------

def load_csv_spectrum(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read a two-column ``wavenumber,value`` CSV, ascending in wavenumber.

    Handles files with and without a header row.
    """
    with open(path) as fh:
        first = fh.readline().split(",")
    try:
        float(first[0]); float(first[1])
        header = None
    except (ValueError, IndexError):
        header = 0

    df = pd.read_csv(path, header=header, usecols=[0, 1], names=["x", "y"] if header is None else None)
    x = np.asarray(df.iloc[:, 0], dtype=np.float64)
    y = np.asarray(df.iloc[:, 1], dtype=np.float64)

    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]

    order = np.argsort(x)
    return x[order], y[order]


def transmittance_to_absorbance(y: np.ndarray) -> np.ndarray:
    """Convert transmittance to absorbance (A = -log10(T)), auto-detecting percent."""
    t = y / 100.0 if np.nanmax(y) > 1.5 else y.copy()
    t = np.clip(t, 1e-6, None)
    return -np.log10(t)


def preprocess_spectrum(
    x: np.ndarray,
    y: np.ndarray,
    grid: np.ndarray,
    truncated_length: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample onto ``grid``, truncate, then min-max normalize.

    Mirrors ``SmilesDataModule._normalize_spectra_batch`` for
    ``spectrum_mode: continuous``: truncation happens *before* the min-max, so
    the normalisation statistics come from exactly the points the model sees.

    ``np.interp`` clamps outside the CSV's measured range, so grid points below
    the CSV's first wavenumber (or above its last) are filled with the nearest
    edge value rather than a real measurement — see ``coverage_bounds``.

    Returns
    -------
        (model_input, grid_truncated): both length ``truncated_length``.
    """
    resampled = np.interp(grid, x, y).astype(np.float32)

    arr = resampled[:truncated_length]
    lo, hi = float(arr.min()), float(arr.max())
    rng = hi - lo
    arr = (arr - lo) / rng if rng > 0 else np.zeros_like(arr)

    return arr.astype(np.float32), grid[:truncated_length]


def coverage_bounds(x: np.ndarray, grid: np.ndarray) -> Tuple[float, float, float]:
    """Return (measured_min, measured_max, fraction_of_grid_actually_measured)."""
    lo, hi = float(x.min()), float(x.max())
    covered = np.count_nonzero((grid >= lo) & (grid <= hi))
    return lo, hi, covered / max(len(grid), 1)


# ----------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------

def _beam_log_probs(model, memory: torch.Tensor, preds: torch.Tensor) -> torch.Tensor:
    """Mean per-token log-probability of each beam, via one teacher-forced decode.

    ``predict_step`` discards the beam scores returned by ``generate``, so a
    confidence signal is recomputed here:

        logp = (1/T) * sum_t log P(y_t | y_<t, spectrum)

    i.e. the average natural-log probability the model assigns to each token it
    actually emitted. 0 means total certainty; -0.7 means the average token was
    drawn at roughly 50% probability.

    Scored positions run from the first token after BOS up to and *including*
    the first EOS — exactly the span that ``skip_special_tokens`` decoding turns
    into the displayed SMILES. ``generate`` keeps appending tokens to beams that
    have already emitted EOS, and those trailing tokens are near-certain
    (usually EOS repeated), so averaging them in would inflate confidence for
    short molecules.

    Note this is *not* the score that ranked the beams: ``generate`` ranks by
    cumulative log-prob under a GNMT length penalty, ``((5+L)/6)**0.7``, not by
    a plain per-token mean. The two orderings agree for equal-length candidates
    and can differ otherwise.

    Parameters
    ----------
        memory: [B, P, d_model] encoder memory
        preds:  [B, K, S] beam token ids

    Returns
    -------
        [B, K] mean log-prob per emitted token.
    """
    B, K, S = preds.shape
    flat = preds.reshape(B * K, S)
    mem = memory.repeat_interleave(K, dim=0)

    logits, _, _ = model.decode(flat, mem)          # [B*K, S, V]
    tgt = flat[:, 1:]                                # next-token targets
    logp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [B*K, S-1]

    pad_id = getattr(model.tokenizer, "pad_token_id", 0)
    eos_id = getattr(model.tokenizer, "eos_token_id", None)

    if eos_id is None:
        mask = (tgt != pad_id).float()
    else:
        # cumsum - self is 0 up to and including the first EOS, >0 strictly after
        is_eos = (tgt == eos_id).int()
        mask = ((is_eos.cumsum(1) - is_eos) == 0).float()
        if pad_id != eos_id:
            mask = mask * (tgt != pad_id).float()

    mean_lp = (tok_lp * mask).sum(1) / mask.sum(1).clamp(min=1)
    return mean_lp.reshape(B, K).detach().cpu()


@torch.no_grad()
def _encode_only(model, spectra: torch.Tensor) -> torch.Tensor:
    return model.encode(spectra, formula=None)


def predict_samples(
    model,
    spectra: torch.Tensor,
    max_formula_len: int = 20,
) -> Tuple[List[List[str]], torch.Tensor]:
    """Run the checkpoint's standard beam search over a batch of spectra.

    Uses ``model.predict_step`` so the decoding path (beam width, formula
    re-ranking, CoCa re-ranking) is identical to ``mode=test``.

    Returns
    -------
        (decoded, scores): decoded[i] is the ranked SMILES list for sample i;
        scores is [B, K] mean per-token log-probability.
    """
    B = spectra.shape[0]
    device = spectra.device
    dummy_smiles = torch.zeros(B, 1, dtype=torch.long, device=device)
    dummy_formula = torch.zeros(B, max_formula_len, dtype=torch.long, device=device)
    dummy_frag = torch.zeros(B, dtype=torch.float32, device=device)

    batch = (spectra, dummy_smiles, dummy_formula, dummy_frag)
    # Lightning wraps predict_step in inference_mode during trainer.test; match it so
    # the GradCAM block's inference_mode(mode=False) escape behaves as it does there.
    with torch.inference_mode():
        preds, _attn, _gc, _agc = model.predict_step(batch, 0)  # preds: [B, K, S]
    preds = preds.clone()  # leave inference-mode tensors behind before reuse

    decoded = []
    for sample_beams in preds:
        beams = model.tokenizer.batch_decode(sample_beams, skip_special_tokens=True)
        decoded.append([b.replace(" ", "") for b in beams])

    with torch.no_grad():
        memory = _encode_only(model, spectra)
        scores = _beam_log_probs(model, memory, preds)

    return decoded, scores


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------

def _mol_summary(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return {"valid": False, "canonical": "", "formula": "", "mw": float("nan")}
    return {
        "valid": True,
        "canonical": Chem.MolToSmiles(mol),
        "formula": CalcMolFormula(mol),
        "mw": Descriptors.MolWt(mol),
    }


def plot_sample_figure(
    name: str,
    raw_x: np.ndarray,
    raw_y: np.ndarray,
    grid_x: np.ndarray,
    model_input: np.ndarray,
    smiles_list: List[str],
    scores: np.ndarray,
    measured_lo: float,
    measured_hi: float,
) -> plt.Figure:
    """Measured spectrum, model input, and a 2x5 grid of the top-10 candidates."""
    n_show = min(len(smiles_list), 10)
    fig = plt.figure(figsize=(20, 15))
    gs = fig.add_gridspec(
        4, 5, height_ratios=[1.0, 1.0, 1.3, 1.3],
        hspace=0.5, wspace=0.10, top=0.93, bottom=0.03, left=0.05, right=0.97,
    )

    # --- measured spectrum, as supplied ---
    ax_raw = fig.add_subplot(gs[0, :])
    ax_raw.plot(raw_x, raw_y, lw=0.8, color="0.25")
    ax_raw.set_title(f"{name} — measured spectrum ({raw_x.min():.0f}–{raw_x.max():.0f} cm$^{{-1}}$, {len(raw_x)} points)")
    ax_raw.set_xlabel("wavenumber (cm$^{-1}$)")
    ax_raw.set_ylabel("intensity (as supplied)")
    ax_raw.grid(alpha=0.25)

    # --- resampled + normalized model input ---
    ax_in = fig.add_subplot(gs[1, :])
    ax_in.plot(grid_x, model_input, lw=0.9, color="tab:blue")
    # Shade the regions of the training grid the CSV does not actually cover;
    # np.interp holds the edge value flat across them.
    if measured_lo > grid_x.min():
        ax_in.axvspan(grid_x.min(), measured_lo, color="tab:red", alpha=0.12)
        ax_in.text(
            (grid_x.min() + measured_lo) / 2, 0.5, "no data\n(edge-filled)",
            ha="center", va="center", fontsize=9, color="tab:red",
        )
    if measured_hi < grid_x.max():
        ax_in.axvspan(measured_hi, grid_x.max(), color="tab:red", alpha=0.12)
    ax_in.set_title("model input — resampled to the training grid, min-max normalised")
    ax_in.set_xlabel("wavenumber (cm$^{-1}$)")
    ax_in.set_ylabel("normalised")
    ax_in.set_xlim(grid_x.min(), grid_x.max())
    ax_in.grid(alpha=0.25)

    # --- top-K candidate structures ---
    for i in range(10):
        ax = fig.add_subplot(gs[2 + i // 5, i % 5])
        ax.axis("off")
        if i >= n_show:
            continue
        smi = smiles_list[i]
        mol = Chem.MolFromSmiles(smi) if smi else None
        score_txt = f"logp {scores[i]:.3f}" if i < len(scores) else ""
        if mol is not None:
            ax.imshow(Draw.MolToImage(mol, size=(320, 320)))
            ax.set_title(f"#{i + 1}  {score_txt}\n{smi}", fontsize=8)
        else:
            ax.text(
                0.5, 0.5, f"invalid SMILES\n{smi or '(empty)'}",
                ha="center", va="center", fontsize=8, color="tab:red",
                transform=ax.transAxes,
            )
            ax.set_title(f"#{i + 1}  {score_txt}", fontsize=8)

    fig.suptitle(f"Top-{n_show} predicted molecules — {name}", fontsize=16, y=0.98)
    return fig


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def run_sample_eval(cfg, ckpt_path: str) -> None:
    """Load ``ckpt_path`` into ``cfg.model`` and evaluate every CSV in ``cfg.samples``."""
    scfg = cfg.samples
    csv_paths = [str(p) for p in scfg.csv_paths]
    missing = [p for p in csv_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"sample CSVs not found: {missing}")

    # --- model: instantiate from cfg then load weights, mirroring mode=test ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = instantiate(cfg.model)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    missing_keys, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if missing_keys:
        print(f"WARNING: {len(missing_keys)} missing keys when loading checkpoint: {missing_keys[:8]}")
    if unexpected:
        print(f"WARNING: {len(unexpected)} unexpected keys in checkpoint: {unexpected[:8]}")
    model = model.to(device).eval()

    # --- wavenumber grid + truncation, taken from the data config ---
    truncated_length = cfg.data.get("truncated_length")
    if truncated_length is None:
        truncated_length = (cfg.data.spectra_length // cfg.data.patch_size) * cfg.data.patch_size
    grid = np.linspace(
        float(scfg.grid_min), float(scfg.grid_max), int(scfg.grid_points), dtype=np.float32
    )
    print(
        f"Training grid: {scfg.grid_min}-{scfg.grid_max} cm^-1 over {scfg.grid_points} points; "
        f"model sees the first {truncated_length} ({grid[0]:.0f}-{grid[truncated_length - 1]:.0f} cm^-1)."
    )

    # --- W&B: a fresh run, never resuming the training run ---
    run_name = scfg.get("wandb_run_name") or f"{cfg.run_name}_samples"
    wandb.init(
        project=cfg.project_name,
        name=run_name,
        job_type="sample_eval",
        tags=["sample_eval", f"ckpt:{cfg.run_id}"],
        config=OmegaConf.to_container(cfg, resolve=True),
        dir=os.environ.get("WANDB_DIR", None),
    )

    table = wandb.Table(
        columns=["sample", "rank", "smiles", "valid", "canonical", "formula", "mol_weight", "mean_logprob"]
    )

    # --- preprocess every CSV into one batch ---
    batch_inputs, meta = [], []
    for path in csv_paths:
        name = os.path.basename(path).removesuffix(".csv")
        x, y = load_csv_spectrum(path)
        if scfg.get("transmittance", False):
            y = transmittance_to_absorbance(y)
        model_input, grid_x = preprocess_spectrum(x, y, grid, truncated_length)
        lo, hi, frac = coverage_bounds(x, grid_x)
        print(
            f"  {name}: {len(x)} points, {x.min():.1f}-{x.max():.1f} cm^-1 -> "
            f"{truncated_length} grid points, {frac:.1%} of the model's range measured."
        )
        batch_inputs.append(model_input)
        meta.append({"name": name, "raw_x": x, "raw_y": y, "grid_x": grid_x,
                     "model_input": model_input, "lo": lo, "hi": hi, "coverage": frac})

    spectra = torch.from_numpy(np.stack(batch_inputs)).to(device)

    # --- inference ---
    decoded, scores = predict_samples(model, spectra)
    top_k = min(int(scfg.get("top_k", 10)), len(decoded[0]))

    # --- per-sample logging ---
    # Accumulated into one payload: these are four independent samples, not a
    # time series, so everything belongs at a single step.
    payload = {}
    for i, m in enumerate(meta):
        smiles_list = decoded[i][:top_k]
        sample_scores = scores[i][:top_k].numpy()

        print(f"\n--- {m['name']}: top-{top_k} predictions ---")
        for rank, smi in enumerate(smiles_list, start=1):
            info = _mol_summary(smi)
            print(f"  {rank:2d}. {smi}  (valid={info['valid']}, logp={sample_scores[rank - 1]:.3f})")
            table.add_data(
                m["name"], rank, smi, info["valid"], info["canonical"],
                info["formula"], info["mw"], float(sample_scores[rank - 1]),
            )

        fig = plot_sample_figure(
            m["name"], m["raw_x"], m["raw_y"], m["grid_x"], m["model_input"],
            smiles_list, sample_scores, m["lo"], m["hi"],
        )
        payload[f"samples/{m['name']}"] = wandb.Image(fig)
        plt.close(fig)

        n_valid = sum(1 for s in smiles_list if Chem.MolFromSmiles(s) is not None)
        payload[f"samples/{m['name']}/valid_fraction"] = n_valid / max(len(smiles_list), 1)
        payload[f"samples/{m['name']}/top1_logprob"] = float(sample_scores[0])
        payload[f"samples/{m['name']}/grid_coverage"] = m["coverage"]

    payload["samples/predictions"] = table
    wandb.log(payload)
    print(f"\nLogged {len(meta)} samples to W&B run '{run_name}'.")
    wandb.finish()
