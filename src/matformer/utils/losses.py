import torch
import torch.nn as nn
import torch.nn.functional as F
import math

#--------------------------------
# BASE LOSS COMPONENTS
#--------------------------------

class LossComponent(nn.Module):
    """The 'Contract' all loss functions must follow."""
    def forward(self, p, t): raise NotImplementedError
    
# --- specific loss implementations ---

class CrossEntropyComp(LossComponent):
    """Teacher-forcing cross-entropy over the shifted target sequence.

    ``p`` are decoder logits ``[B, L, V]`` aligned to predicting ``t[:, 1:]``
    (the target with BOS removed). Padding positions are ignored.
    """
    inputs = ("logits", "tokens")
    def __init__(self, token_weights=None, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        # token_weights: dict mapping token_id (int) -> float weight multiplier.
        # Keys from Hydra/YAML arrive as strings, so coerce to int.
        self._token_weights = {int(k): float(v) for k, v in token_weights.items()} if token_weights else None

    def _weight_tensor(self, V: int, device, dtype) -> "torch.Tensor | None":
        if self._token_weights is None:
            return None
        w = torch.ones(V, device=device, dtype=dtype)
        for tok_id, wt in self._token_weights.items():
            if tok_id < V:
                w[tok_id] = wt
        return w

    def forward(self, p, t): # p: logits, t: labels
        V = p.shape[-1]
        loss = F.cross_entropy(
            p.reshape(-1, V),
            t[:, 1:].reshape(-1),
            weight=self._weight_tensor(V, p.device, p.dtype),
            ignore_index=self.pad_id,
        )
        return {"loss": loss}

class CrossEntropyFragmentComp(LossComponent):
    inputs = ("logits", "tokens")
    def __init__(self, token_weights=None, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self._token_weights = {int(k): float(v) for k, v in token_weights.items()} if token_weights else None

    def _weight_tensor(self, V: int, device, dtype) -> "torch.Tensor | None":
        if self._token_weights is None:
            return None
        w = torch.ones(V, device=device, dtype=dtype)
        for tok_id, wt in self._token_weights.items():
            if tok_id < V:
                w[tok_id] = wt
        return w

    def forward(self, p, t): # p: logits, t: labels
        B = p.shape[0]
        V = p.shape[-1]
        ce_flat = F.cross_entropy(
            p.reshape(-1, V),
            t[:, 1:].reshape(-1),
            weight=self._weight_tensor(V, p.device, p.dtype),
            ignore_index=self.pad_id,
            reduction="none",
        ).reshape(B, -1)

        mask = (t[:, 1:] != self.pad_id).float()
        ce_per_example = (ce_flat * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        return {"loss": ce_per_example}
    
class InfoNCEComp(LossComponent):
    """Symmetric InfoNCE between unimodal SMILES CLS and pooled spectrum memory latents.

    ``log_temp`` is the log of the logit scale 1/tau (learnable; tau logged as
    ``temperature``). Off-diagonal pairs that are the same molecule are not negatives:
    SMILES augmentation puts several copies of a molecule (identical spectrum, different
    SMILES string) in one batch, so pairs whose spectra are identical are masked out.
    """
    inputs = ("smiles_latent", "spectrum_latent", "spectra")
    def __init__(self, temperature_init: float = 0.07, mask_same_molecule: bool = True):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(math.log(1 / temperature_init))) # learnable, trains via loss_strategy
        self.mask_same_molecule = mask_same_molecule

    def forward(self, s_lat, v_lat, spectra=None):
        scale = self.log_temp.exp().clamp(max=100.0)
        sim = (s_lat @ v_lat.T) * scale
        B = s_lat.size(0)
        labels = torch.arange(B, device=s_lat.device)
        n_masked = sim.new_zeros(())
        if self.mask_same_molecule and spectra is not None:
            mol_id = torch.unique(spectra.reshape(B, -1), dim=0, return_inverse=True)[1]
            same = (mol_id[:, None] == mol_id[None, :]) & ~torch.eye(B, dtype=torch.bool, device=sim.device)
            sim = sim.masked_fill(same, float("-inf"))
            n_masked = same.sum().to(sim.dtype) / B
        loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))
        return {"loss": loss, "temperature": (1.0 / scale).detach(),
                "masked_negatives_per_row": n_masked.detach()}
    
class L1Comp(LossComponent):
    def forward(self, p, t):
        loss = F.l1_loss(p, t)
        return {"loss": loss}
    
class MSEComp(LossComponent):
    def forward(self, p, t):
        loss = F.mse_loss(p, t)
        return {"loss": loss}

#--------------------------------
# STRATEGIES
#--------------------------------

class LossStrategy(nn.Module):
    """The 'Contract' for all loss strategies. """
    requires_manual_optimization: bool = False

    def forward(self, outputs, batch, batch_idx) -> dict:
        raise NotImplementedError
    
class SingleLossManager(LossStrategy):
    """Wrap a single ``LossComponent`` and feed it ``batch[1]`` as the target."""
    
    def __init__(self, loss_fn: nn.Module, name: str = "main"):
        super().__init__()
        self.loss_fn = loss_fn
        self.name = name

    def forward(self, outputs, batch, batch_idx):
        p = outputs["logits"].float().contiguous()
        t = batch[1].long().contiguous()
        return self.loss_fn(p, t)

class MultiLossManager(LossStrategy):
    """Wrap multiple ``LossComponent`` functions, weighting them as indicated"""
    
    def __init__(self, components: dict, weights: dict):
        super().__init__()
        self.components = nn.ModuleDict(components)
        self.weights = weights

    def forward(self, outputs, batch, batch_idx):
        pool = {**outputs, "tokens": batch[1], "spectra": batch[0]}
        total, logs = 0.0, {}
        for name, comp in self.components.items():
            res = comp(*(pool[k] for k in comp.inputs))
            w = self.weights.get(name, 1.0)
            total = total + w * res["loss"]
            logs[f"{name}_loss"] = res["loss"] if self.requires_manual_optimization else res["loss"].detach()
            for key, val in res.items():  # diagnostics (e.g. contrastive temperature)
                if key != "loss":
                    logs[f"{name}_{key}"] = val
        logs["loss"] = total
        return logs


class MultiTaskLossManager(MultiLossManager):
    """Per-component losses kept attached to the graph for torchjd ``mtl_backward``
    (UPGrad aggregation in ``_shared_step``), rather than a fixed weighted sum."""
    requires_manual_optimization: bool = True

    def __init__(self, components: dict, weights: dict = None):
        super().__init__(components, weights or {})


#--------------------------------
# ISOMER ORACLE LOSS
#--------------------------------

class IsomerOracleLoss(LossComponent):
    """
    Oracle cross-entropy loss over constitutional isomers drawn from the
    training corpus.

    For each sample in the batch the model's decoder output (logits) is scored
    against K+1 candidate sequences: the canonical SMILES plus up to K isomers
    that share the same molecular formula.  The per-sample loss is the minimum
    CE across all candidates, so the model is not penalised for predicting any
    valid constitutional isomer.

    When no isomers are available for a sample (unique formula in the training
    set) the loss reduces to plain cross-entropy on the canonical sequence.

    Parameters
    ----------
    pad_id : int
        Token ID used for padding (excluded from loss via ``ignore_index``).
    """

    def __init__(self, pad_id: int = 0, token_weights=None):
        super().__init__()
        self.pad_id = pad_id
        self._token_weights = {int(k): float(v) for k, v in token_weights.items()} if token_weights else None

    def _weight_tensor(self, V: int, device, dtype) -> "torch.Tensor | None":
        if self._token_weights is None:
            return None
        w = torch.ones(V, device=device, dtype=dtype)
        for tok_id, wt in self._token_weights.items():
            if tok_id < V:
                w[tok_id] = wt
        return w

    def forward(self, logits, targets, alt_targets=None):
        """
        Parameters
        ----------
        logits : Tensor [B, L, V]
            Raw (pre-softmax) decoder outputs.
        targets : Tensor [B, L+1]
            Canonical SMILES token IDs including leading BOS and trailing EOS.
        alt_targets : Tensor [B, K, L_iso] or None
            Isomer token ID sequences padded to a common length, including BOS
            and trailing EOS.  An all-zero slice indicates a missing isomer
            (padding for samples with fewer than K isomers).

        Returns
        -------
        dict with keys ``"loss"`` (oracle mean) and ``"canonical_loss"``
        (mean canonical CE, logged for diagnostics).
        """
        B, L, V = logits.shape
        weight = self._weight_tensor(V, logits.device, logits.dtype)

        # --- canonical CE per sample ---
        canon_tgt = targets[:, 1:]  # strip BOS → [B, L_canon]
        # Align length with logits dimension L
        L_canon = canon_tgt.shape[1]
        if L_canon > L:
            canon_tgt = canon_tgt[:, :L]
        elif L_canon < L:
            pad = canon_tgt.new_zeros(B, L - L_canon)
            canon_tgt = torch.cat([canon_tgt, pad], dim=1)

        ce_flat = F.cross_entropy(
            logits.reshape(-1, V),
            canon_tgt.reshape(-1),
            weight=weight,
            ignore_index=self.pad_id,
            reduction="none",
        ).reshape(B, L)  # [B, L]
        mask = (canon_tgt != self.pad_id).float()
        canonical_loss = (ce_flat * mask).sum(-1) / mask.sum(-1).clamp(min=1)  # [B]

        if alt_targets is None or alt_targets.shape[1] == 0:
            return {"loss": canonical_loss.mean(), "canonical_loss": canonical_loss.mean()}

        K = alt_targets.shape[1]

        # --- isomer CE per sample per isomer ---
        iso_tgt = alt_targets[:, :, 1:]  # strip BOS → [B, K, L_iso-1]
        L_iso = iso_tgt.shape[2]

        # Align isomer target length with logits
        L_eff = min(L, L_iso)
        iso_tgt = iso_tgt[:, :, :L_eff]               # [B, K, L_eff]
        logits_eff = logits[:, :L_eff, :]              # [B, L_eff, V]

        # Expand logits across K: [B, K, L_eff, V] → [B*K*L_eff, V]
        logits_k = logits_eff.unsqueeze(1).expand(-1, K, -1, -1)

        iso_ce_flat = F.cross_entropy(
            logits_k.reshape(-1, V),
            iso_tgt.reshape(-1),
            weight=weight,
            ignore_index=self.pad_id,
            reduction="none",
        ).reshape(B, K, L_eff)  # [B, K, L_eff]

        iso_mask = (iso_tgt != self.pad_id).float()  # [B, K, L_eff]
        iso_len = iso_mask.sum(-1).clamp(min=1)       # [B, K]
        iso_loss = (iso_ce_flat * iso_mask).sum(-1) / iso_len  # [B, K]

        # Zero out isomers that were entirely padding (samples with < K isomers)
        has_content = iso_mask.any(-1)  # [B, K] bool
        iso_loss = iso_loss.masked_fill(~has_content, float("inf"))

        # Oracle: per-sample minimum across canonical + all isomers
        all_losses = torch.cat([canonical_loss.unsqueeze(1), iso_loss], dim=1)  # [B, K+1]
        oracle_loss = all_losses.min(dim=1).values  # [B]

        return {"loss": oracle_loss.mean(), "canonical_loss": canonical_loss.mean()}


class IsomerAwareLossManager(LossStrategy):
    """
    Drop-in replacement for ``SingleLossManager`` that uses
    ``IsomerOracleLoss`` when a 4-element batch (with pre-collated isomers)
    is received, and falls back to plain CE on 3-element batches.
    """

    def __init__(self, pad_id: int = 0, token_weights=None):
        super().__init__()
        self.loss_fn = IsomerOracleLoss(pad_id=pad_id, token_weights=token_weights)

    def forward(self, outputs, batch, batch_idx):
        model_output = outputs["logits"]
        target = batch[1]
        # batch[3] is isomers [B, K, L] (long, 3-D) when use_isomer_loss=True,
        # or frag_weights [B] (float32, 1-D) on val/test batches and plain CE runs.
        _b3 = batch[3] if len(batch) >= 4 else None
        alt_smiles = _b3 if (
            _b3 is not None
            and isinstance(_b3, torch.Tensor)
            and _b3.dim() == 3
        ) else None

        p = model_output.float().contiguous()
        t = target.long().contiguous()

        if alt_smiles is not None:
            alt_smiles = alt_smiles.long().contiguous()
            if alt_smiles.shape[1] == 0:  # empty — no isomers in this batch
                alt_smiles = None

        return self.loss_fn(p, t, alt_smiles)