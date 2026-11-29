import abc
import os as _os
from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor
from typing import Optional

import numpy as _np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from rdkit import Chem as _Chem

from .tokenization import TokenizerWrapper

# ---------------------------------------------------------------------------
# Functional group classification head — constants and label computation
# ---------------------------------------------------------------------------

# 11 classes chosen for distinct IR signatures and coverage of problematic categories
FG_HEAD_SMARTS: dict = {
    'aromatic_ring':     'a1aaaaa1',
    'ether_ester':       '[#6][OX2][#6]',
    'hydroxyl_alcohol':  '[OX2H]',
    'aliphatic_chain':   '[CX4H2;!r][CX4H2;!r][CX4H2;!r]',
    'amide_lactam':      '[CX3](=O)[NX3]',
    'carbonyl_nonamide': '[CX3;!$(C(=O)N)](=O)',
    'halogen':           '[#6][F,Cl,Br,I]',
    'n_heterocycle':     '[#7;a]',
    'carboxylic_acid':   '[CX3](=O)[OX2H1]',
    'alkene':            '[CX3]=[CX3]',
    'nitro':             '[N+](=O)[O-]',
}

FG_CLASS_NAMES: list = list(FG_HEAD_SMARTS.keys())
N_FG_CLASSES: int = len(FG_HEAD_SMARTS)

_FG_HEAD_PATTERNS: Optional[dict] = None


def _get_fg_head_patterns() -> dict:
    global _FG_HEAD_PATTERNS
    if _FG_HEAD_PATTERNS is None:
        _FG_HEAD_PATTERNS = {k: _Chem.MolFromSmarts(v) for k, v in FG_HEAD_SMARTS.items()}
    return _FG_HEAD_PATTERNS


def _smiles_to_fg_row(smiles: str) -> list:
    mol = _Chem.MolFromSmiles(smiles)
    if mol is None:
        return [0.0] * N_FG_CLASSES
    pats = _get_fg_head_patterns()
    return [1.0 if p is not None and mol.HasSubstructMatch(p) else 0.0 for p in pats.values()]


def compute_fg_labels_array(smiles_list: list, n_workers: int = 8) -> "_np.ndarray":
    """Return [N, N_FG_CLASSES] float32 binary array from a list of SMILES strings."""
    with _ThreadPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(_smiles_to_fg_row, smiles_list))
    return _np.array(rows, dtype=_np.float32)


def compute_fg_pos_weights(fg_labels: "_np.ndarray", clip_max: float = 20.0) -> list:
    """Compute per-class BCE pos_weight = n_neg / n_pos, clipped to clip_max.

    Call with the output of compute_fg_labels_array on the training set to get
    values suitable for FGClassificationHead's ``pos_weight`` config parameter.
    """
    n_pos = fg_labels.sum(axis=0).clip(min=1)
    n_neg = (len(fg_labels) - fg_labels.sum(axis=0)).clip(min=1)
    return (n_neg / n_pos).clip(max=clip_max).tolist()

# Atomic weights (g/mol) for the 10 tracked elements, indexed to match featurize_stoichiometry:
# H=0, C=1, O=2, N=3, S=4, P=5, F=6, Cl=7, Br=8, I=9
_ATOMIC_WEIGHTS = torch.tensor(
    [1.008, 12.011, 15.999, 14.007, 32.06, 30.974, 18.998, 35.45, 79.904, 126.904],
    dtype=torch.float32,
)


class AuxHead(nn.Module, abc.ABC):
    """Base class for auxiliary prediction heads."""

    def __init__(self, d_model: int, weight: float):
        super().__init__()
        self.weight = weight

    @abc.abstractmethod
    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        """Compute the auxiliary loss given predictions and the current batch."""
        ...

class AtomPresenceHead(AuxHead):
    """Binary cross-entropy — is each of N elements present?

    Target: (atom_counts > 0).float() from batch[2], shape [B, 10].
    Output: logits of shape [B, 10]; BCEWithLogitsLoss applied element-wise.
    """

    def __init__(self, d_model: int, weight: float = 0.1):
        super().__init__(d_model, weight)
        self.linear = nn.Linear(d_model, 10)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.linear(pooled)

    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        assert batch[2].shape[1] == 10, (
            "batch[2] is formula token IDs (shape [..., max_formula_len]), not atom counts. "
            "Disable AtomPresenceHead when using formula tokenization."
        )
        atom_counts = batch[2].float()
        target = (atom_counts > 0).float()
        return F.binary_cross_entropy_with_logits(pred, target)


class AtomCountHead(AuxHead):
    """Cross entropy on formula tokens

    Target: batch[2].float(), shape [B, 10].
    Output: predictions of shape [B, 10].
    """

    def __init__(self, 
                 d_model: int,
                 max_formula_len: int,
                 weight: float = 0.1):
        super().__init__(d_model, weight)
        self.linear = nn.Linear(d_model, max_formula_len)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.linear(pooled)

    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        print(f"pred shape: {pred.shape}")
        print(f"target shape: {batch[2].shape}")
        loss = self.loss_fn(
            pred.view(-1, pred.size(-1)),
            batch[2].view(-1)
        )
        return loss


class UnsaturationHead(AuxHead):
    """MSE on degree of unsaturation (DoU), derived from atom counts.

    DoU = (2C + 2 + N - H - F - Cl - Br - I) / 2
    Indices: H=0, C=1, O=2, N=3, S=4, P=5, F=6, Cl=7, Br=8, I=9

    Output: scalar per sample [B, 1].
    """

    def __init__(self, d_model: int, weight: float = 0.05):
        super().__init__(d_model, weight)
        self.linear = nn.Linear(d_model, 1)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.linear(pooled)  # [B, 1]

    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        assert batch[2].shape[1] == 10, (
            "batch[2] is formula token IDs (shape [..., max_formula_len]), not atom counts. "
            "Disable UnsaturationHead when using formula tokenization."
        )
        counts = batch[2].float()  # [B, 10]
        H = counts[:, 0]
        C = counts[:, 1]
        N = counts[:, 3]
        F_ = counts[:, 6]
        Cl = counts[:, 7]
        Br = counts[:, 8]
        I = counts[:, 9]
        dou = (2 * C + 2 + N - H - F_ - Cl - Br - I) / 2.0  # [B]
        target = dou.unsqueeze(1)  # [B, 1]
        return F.mse_loss(pred, target)


class MolWeightHead(AuxHead):
    """MSE on approximate molecular weight derived from atom counts.

    MW = sum(count_i * atomic_weight_i) for the 10 tracked elements.
    Output: scalar per sample [B, 1].
    """

    def __init__(self, d_model: int, weight: float = 0.05):
        super().__init__(d_model, weight)
        self.linear = nn.Linear(d_model, 1)
        # register as buffer so it moves with the module to the right device
        self.register_buffer("atomic_weights", _ATOMIC_WEIGHTS)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.linear(pooled)  # [B, 1]

    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        assert batch[2].shape[1] == 10, (
            "batch[2] is formula token IDs (shape [..., max_formula_len]), not atom counts. "
            "Disable MolWeightHead when using formula tokenization."
        )
        counts = batch[2].float()  # [B, 10]
        mw = (counts * self.atomic_weights).sum(dim=1, keepdim=True)  # [B, 1]
        return F.mse_loss(pred, mw)

class FormulaAlignmentHead(AuxHead):
    """IR–formula alignment via InfoNCE (CLIP-style bidirectional contrastive loss).

    During training, each IR spectrum must be closer to its own formula embedding
    than to every other formula in the batch, and vice versa. The formula embedding
    is entirely internal to the head and is discarded at inference — no formula
    reaches the encoder or decoder during the forward pass.

    Loss mode is controlled by `contrastive`:
      True  (default) — InfoNCE with in-batch negatives
      False           — cosine embedding loss, attraction-only (legacy behaviour)

    batch[2]: [B, max_formula_len] integer token IDs.
    """

    def __init__(
        self,
        d_model: int,
        formula_vocab_size: int,
        weight: float = 0.1,
        pad_token_id: int = 0,
        contrastive: bool = True,
        temperature: float = 0.1 #0.07,
    ):
        super().__init__(d_model, weight)
        self.pad_token_id = pad_token_id
        self.contrastive = contrastive
        self.temperature = temperature
        self.formula_embedding = nn.Embedding(
            formula_vocab_size, d_model, padding_idx=pad_token_id
        )
        self.formula_proj = nn.Linear(d_model, d_model)
        self.ir_proj = nn.Linear(d_model, d_model)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.ir_proj(pooled)  # [B, d_model]

    def _encode_formula(self, formula_tok: Tensor) -> Tensor:
        emb = self.formula_embedding(formula_tok)          # [B, L, d_model]
        mask = (formula_tok != self.pad_token_id).float().unsqueeze(-1)  # [B, L, 1]
        vec = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)            # [B, d_model]
        return self.formula_proj(vec)

    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        formula_tok = batch[2]                             # [B, max_formula_len]
        formula_vec = self._encode_formula(formula_tok)   # [B, d_model]

        if not self.contrastive:
            target = torch.ones(pred.size(0), device=pred.device)
            return F.cosine_embedding_loss(pred, formula_vec, target)

        # Previous implementation (attraction-only, no in-batch negatives):
        # target = torch.ones(pred.size(0), device=pred.device)
        # return F.cosine_embedding_loss(pred, formula_vec, target)

        # InfoNCE — CLIP bidirectional cross-entropy over in-batch negatives
        ir  = F.normalize(pred,        dim=-1)  # [B, d_model]
        fml = F.normalize(formula_vec, dim=-1)  # [B, d_model]
        logits = ir @ fml.T / self.temperature  # [B, B]; diagonal = correct pairs
        labels = torch.arange(pred.size(0), device=pred.device)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        return loss

class DecoderFingerprintHead(AuxHead):
      """BCE multi-label prediction of Morgan FP bits from decoder output.

      Applied to mean-pooled decoder hidden states — the decoder has cross-attended
      to the full encoder memory and should carry all structural information by EOS.
      Gradient flows back through decoder cross-attention into the encoder, shaping
      it from the decoder's perspective rather than via global compression.

      batch[4]: [B, fp_bits] float32 Morgan fingerprint bit vectors.
      """
  
      def __init__(self, d_model: int, fp_bits: int = 2048, weight: float = 0.1):
          super().__init__(d_model, weight)
          self.fp_bits = fp_bits
          self.head = nn.Linear(d_model, fp_bits)

      def forward(self, decoder_output: torch.Tensor) -> torch.Tensor:
          pooled = decoder_output.mean(dim=1)   # [B, d_model]
          return self.head(pooled)              # [B, fp_bits] logits

      def compute_loss(self, pred: torch.Tensor, batch) -> torch.Tensor:
          if len(batch) < 5:
              return torch.tensor(0.0, device=pred.device)
          target = batch[4].to(pred.device)    # [B, fp_bits] binary float
          return F.binary_cross_entropy_with_logits(pred, target)

class DecoderFormulaHead(AuxHead):
    """IR–formula alignment loss applied to decoder hidden states.

    Identical to FormulaAlignmentHead except the IR representation comes from
    mean-pooled decoder output rather than pooled encoder memory. The formula
    embedding is internal to the head and discarded at inference.

    forward() receives decoder_output [B, L, d_model] and pools over L.

    batch[2]: [B, max_formula_len] integer token IDs.
    """

    def __init__(
        self,
        d_model: int,
        formula_vocab_size: int,
        weight: float = 0.1,
        pad_token_id: int = 0,
        contrastive: bool = True,
        temperature: float = 0.1,
    ):
        super().__init__(d_model, weight)
        self.pad_token_id = pad_token_id
        self.contrastive = contrastive
        self.temperature = temperature
        self.formula_embedding = nn.Embedding(
            formula_vocab_size, d_model, padding_idx=pad_token_id
        )
        self.formula_proj = nn.Linear(d_model, d_model)
        self.dec_proj = nn.Linear(d_model, d_model)

    def forward(self, decoder_output: Tensor) -> Tensor:
        # decoder_output: [B, L, d_model]  →  mean pool  →  [B, d_model]
        pooled = decoder_output.mean(dim=1)
        return self.dec_proj(pooled)

    def _encode_formula(self, formula_tok: Tensor) -> Tensor:
        emb = self.formula_embedding(formula_tok)          # [B, L, d_model]
        mask = (formula_tok != self.pad_token_id).float().unsqueeze(-1)  # [B, L, 1]
        vec = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)            # [B, d_model]
        return self.formula_proj(vec)

    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        formula_tok = batch[2]                             # [B, max_formula_len]
        formula_vec = self._encode_formula(formula_tok)   # [B, d_model]

        if not self.contrastive:
            target = torch.ones(pred.size(0), device=pred.device)
            return F.cosine_embedding_loss(pred, formula_vec, target)

        # InfoNCE — CLIP bidirectional cross-entropy over in-batch negatives
        ir  = F.normalize(pred,        dim=-1)  # [B, d_model]
        fml = F.normalize(formula_vec, dim=-1)  # [B, d_model]
        logits = ir @ fml.T / self.temperature  # [B, B]; diagonal = correct pairs
        labels = torch.arange(pred.size(0), device=pred.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


class FingerprintAlignmentHead(AuxHead):
    """IR–fingerprint alignment via InfoNCE (CLIP-style bidirectional contrastive loss).

    Aligns the pooled encoder latent (from IR spectra) with a learned projection of
    Morgan (ECFP) fingerprints. Fingerprints encode molecular substructure — functional
    groups, ring systems, connectivity — which is exactly what the decoder must reconstruct,
    making this a richer supervision signal than formula alignment.

    The fingerprint projection is learned from scratch; fingerprints themselves are
    fixed bit vectors precomputed in the data pipeline and passed as batch[4].
    The entire head is discarded at inference.

    batch[4]: [B, fp_bits] float32 Morgan fingerprint bit vectors.
              Returns zero loss gracefully when batch[4] is absent (e.g. val batches
              where fingerprints were not precomputed).
    """

    def __init__(
        self,
        d_model: int,
        fp_bits: int = 2048,
        weight: float = 0.1,
        temperature: float = 0.07,
    ):
        super().__init__(d_model, weight)
        self.temperature = temperature
        self.fp_proj = nn.Sequential(
            nn.Linear(fp_bits, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ir_proj = nn.Linear(d_model, d_model)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.ir_proj(pooled)  # [B, d_model]

    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        if len(batch) < 5:
            return torch.tensor(0.0, device=pred.device)
        fp = batch[4].to(pred.device)                           # [B, fp_bits]
        fp_vec = self.fp_proj(fp)                               # [B, d_model]

        ir   = F.normalize(pred,   dim=-1)                      # [B, d_model]
        fvec = F.normalize(fp_vec, dim=-1)                      # [B, d_model]
        logits = ir @ fvec.T / self.temperature                 # [B, B]
        labels = torch.arange(pred.size(0), device=pred.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    
class FormulaRegressionHead(AuxHead):
    """Regress atom counts [H, C, O, N, S, P, F, Cl, Br, I] from pooled encoder output.

    Training: MSE loss against batch[2] atom count vectors [B, 10].
    Inference: predicted counts (rounded to int) are used by
               BaseSmilesTransformer._rerank_by_formula() to prefer formula-matching
               beams.  Name this head 'formula_regression' in the config to activate
               the beam reranker automatically.

    Requires batch[2].shape[1] == 10 (raw atom counts). Disable when batch[2]
    is formula token IDs (AssertionError will be raised if misconfigured).
    """

    _ELEMENTS = ["H", "C", "O", "N", "S", "P", "F", "Cl", "Br", "I"]
    _ELEM_IDX  = {e: i for i, e in enumerate(_ELEMENTS)}

    def __init__(self, d_model: int, weight: float = 0.1):
        super().__init__(d_model, weight)
        self.proj = nn.Linear(d_model, 10)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.proj(pooled)  # [B, 10] raw float predictions

    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        assert batch[2].shape[1] == 10, (
            "batch[2] is formula token IDs (shape [..., max_formula_len]), not atom counts. "
            "Disable FormulaRegressionHead when using formula tokenization."
        )
        counts = batch[2].float()
        return F.mse_loss(pred, counts)

    @classmethod
    def smiles_to_counts(cls, smi: str):
        """Return [10] long tensor of H,C,O,N,S,P,F,Cl,Br,I counts, or None for invalid SMILES.

        Uses AddHs so the H count matches the molecular formula (includes implicit H).
        """
        from rdkit import Chem as _Chem
        mol = _Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        mol = _Chem.AddHs(mol)
        counts = torch.zeros(10, dtype=torch.long)
        for atom in mol.GetAtoms():
            idx = cls._ELEM_IDX.get(atom.GetSymbol())
            if idx is not None:
                counts[idx] += 1
        return counts


class FGClassificationHead(AuxHead):
    """Multi-label functional group prediction from pooled encoder output.

    Predicts N_FG_CLASSES binary labels via weighted BCE, forcing the encoder to
    attend to the spectral fingerprint regions that distinguish each class:
    C=O ~1700 cm⁻¹ for carbonyls, C-X stretches for halogens, ring breathing
    modes for N-heterocycles, etc.  Gradients flow into the encoder, shaping its
    representation toward features that are currently underweighted for rare classes.

    Requires ``compute_fg_labels: true`` in the data module config so that
    batch[5] carries the [B, N_FG_CLASSES] binary target tensor.  When batch[5]
    is absent (len(batch) < 6) the head returns 0.0 loss gracefully, making it
    safe to enable without modifying val/test pipelines.

    Args:
        d_model:      Encoder hidden dimension.
        weight:       Loss multiplier in the total training objective.
        n_fg_classes: Number of FG classes (default: N_FG_CLASSES = 11).
        hidden_dim:   If set, a 2-layer MLP (d_model → hidden_dim → n_fg_classes)
                      is used; otherwise a single linear projection.
        pos_weight:   Per-class BCE positive weight, length n_fg_classes.
                      Set to n_neg/n_pos per class to upweight rare groups.
                      Use ``compute_fg_pos_weights(fg_labels_array)`` to derive
                      these from the training set.  Defaults to uniform (1.0).
    """

    def __init__(
        self,
        d_model: int,
        weight: float = 0.1,
        n_fg_classes: int = N_FG_CLASSES,
        hidden_dim: Optional[int] = None,
        pos_weight: Optional[list] = None,
    ):
        super().__init__(d_model, weight)
        if hidden_dim is not None:
            self.head = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, n_fg_classes),
            )
        else:
            self.head = nn.Linear(d_model, n_fg_classes)
        pw = (torch.tensor(pos_weight, dtype=torch.float32)
              if pos_weight is not None else torch.ones(n_fg_classes))
        self.register_buffer('pos_weight', pw)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.head(pooled)  # [B, n_fg_classes]

    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        if len(batch) < 6:
            return torch.tensor(0.0, device=pred.device)
        target = batch[5].to(pred.device)  # [B, n_fg_classes]
        return F.binary_cross_entropy_with_logits(
            pred, target, pos_weight=self.pos_weight.to(pred.device)
        )


class IsomerContrastiveHead(AuxHead):
    """Pushes apart encoder representations of constitutional isomers in the batch.

    For every pair (i, j) with i < j where batch[2][i] == batch[2][j] (same molecular
    formula), applies a hinge repulsion: max(0, cos_sim(enc_i, enc_j) − margin).

    Same-formula pairs are constitutional isomers — the encoder already receives the
    correct SMILES gradient via CE, but this head adds explicit discrimination pressure
    so the encoder must go beyond stoichiometry and encode structural/topological features.

    If no same-formula pairs exist in the batch, returns zero loss gracefully (common
    for small batch sizes or datasets with high formula diversity).

    Works with both batch[2] formats:
      [B, 10]  atom count vectors     — compare exact numeric equality
      [B, L]   formula token ID seqs  — compare exact sequence equality
    """

    def __init__(self, d_model: int, weight: float = 0.05, margin: float = 0.3):
        super().__init__(d_model, weight)
        self.margin = margin
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, pooled: Tensor) -> Tensor:
        return self.proj(pooled)  # [B, d_model]

    def compute_loss(self, pred: Tensor, batch) -> Tensor:
        formula = batch[2]  # [B, 10] or [B, L]

        # [B, B] True where rows are identical (same formula)
        eq = (formula.unsqueeze(0) == formula.unsqueeze(1)).all(-1)  # [B, B]
        eq.fill_diagonal_(False)
        upper = torch.triu(eq, diagonal=1)  # upper triangle — each pair counted once

        if not upper.any():
            return torch.tensor(0.0, device=pred.device)

        normed     = F.normalize(pred, dim=-1)       # [B, d_model]
        sim_matrix = normed @ normed.T                # [B, B]
        iso_sims   = sim_matrix[upper]               # (n_pairs,)
        return F.relu(iso_sims - self.margin).mean()


class FingerprintPredictionHead(AuxHead):
      """BCE multi-label substructure prediction from pooled encoder output.

      Non-contrastive: each of fp_bits bits is supervised independently.
      Gradient tells the encoder to encode substructure-relevant spectral
      features — no inter-sample discrimination pressure, no false negatives,
      no temperature sensitivity.

      batch[4]: [B, fp_bits] float32 Morgan fingerprint bit vectors.
      """
  
      def __init__(self, d_model: int, fp_bits: int = 2048, weight: float = 0.05):
          super().__init__(d_model, weight)
          self.head = nn.Linear(d_model, fp_bits)

      def forward(self, pooled: Tensor) -> Tensor:
          return self.head(pooled)  # [B, fp_bits] logits

      def compute_loss(self, pred: Tensor, batch) -> Tensor:
          if len(batch) < 5:
              return torch.tensor(0.0, device=pred.device)
          target = batch[4].to(pred.device)  # [B, fp_bits] binary float
          return F.binary_cross_entropy_with_logits(pred, target)
