"""Positional-encoding strategies and a unified self-attention interface.

Two paradigms are supported behind a single ``pos_enc`` knob:

* ``rope``       — rotary position embedding injected *inside* attention
                   (relative; KV-cache aware via ``position_offset``). No input add.
* ``sin``        — fixed sinusoidal absolute encoding *added* to the embeddings.
* ``learned``    — learned absolute position embedding added to the embeddings.

The selection fans out to two collaborating components, each resolved from a
registry (no scattered ``if pos_enc == ...`` branches at the call sites):

* a **self-attention module** built per layer (``build_self_attention``), all
  sharing one ``forward(x, key_padding_mask, is_causal, past_key_value, use_cache)
  -> (out, new_kv)`` signature, and
* an **input positional module** built once per model (``build_input_positional``)
  and applied to the token/patch embeddings before the encoder/decoder stack
  (``nn.Identity`` for ``rope``).
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .attention import RoPEMultiheadAttention

__all__ = [
    "SinusoidalPositionalEncoding",
    "LearnedPositionalEncoding",
    "RoPESelfAttention",
    "VanillaSelfAttention",
    "build_self_attention",
    "build_input_positional",
]

# --- input positional encodings (applied to embeddings) ---

class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal absolute encoding (Vaswani et al.).

    Scales the embeddings by ``sqrt(d_model)`` before adding the encoding, matching
    the canonical recipe used throughout this codebase.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0):
        super().__init__()
        self.scale = math.sqrt(d_model)
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # non-persistent: deterministic, recomputed at init (no state-dict key churn)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.scale + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class LearnedPositionalEncoding(nn.Module):
    """Learned absolute position embedding (BERT-style), added to the embeddings."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0):
        super().__init__()
        self.max_len = max_len
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds learned positional max_len {self.max_len}"
            )
        positions = torch.arange(seq_len, device=x.device)
        return self.dropout(x + self.pos_embedding(positions).unsqueeze(0))


# --- self-attention modules (unified interface) ---

class RoPESelfAttention(nn.Module):
    """Self-attention with rotary position embedding.

    Thin adapter over :class:`RoPEMultiheadAttention` exposing the unified
    interface and threading the KV cache (``position_offset`` derived from the
    cached key length).
    """

    def __init__(self, d_model: int, nhead: int, max_seq_len: int,
                 dropout: float = 0.0, batch_first: bool = True,
                 head_agg: str = "standard"):
        super().__init__()
        self.batch_first = batch_first
        self.attn = RoPEMultiheadAttention(d_model, nhead, max_seq_len, batch_first=batch_first,
                                           dropout=dropout, head_agg=head_agg)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None,
                is_causal: bool = False, past_key_value=None, use_cache: bool = False
                ) -> Tuple[torch.Tensor, Optional[tuple]]:
        position_offset = past_key_value[0].shape[2] if past_key_value is not None else 0
        attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: True = padding; SDPA's boolean attn_mask: True = attend -> invert
            attn_mask = (~key_padding_mask.bool()).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        result = self.attn(x, attn_mask=attn_mask, is_causal=is_causal,
                           past_key_value=past_key_value, use_cache=use_cache,
                           position_offset=position_offset)
        if use_cache:
            out, new_kv = result
        else:
            out, new_kv = result, None
        return out, new_kv


class VanillaSelfAttention(nn.Module):
    """Standard multi-head self-attention (absolute-PE paradigm).

    Wraps :class:`torch.nn.MultiheadAttention` behind the unified interface and
    builds the causal mask internally when ``is_causal``. Incremental KV caching
    is not supported by ``nn.MultiheadAttention``, so ``new_kv`` is always ``None``.
    """

    def __init__(self, d_model: int, nhead: int, max_seq_len: int,
                 dropout: float = 0.0, batch_first: bool = True,
                 head_agg: str = "standard"):
        super().__init__()
        self.batch_first = batch_first
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                          batch_first=batch_first)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None,
                is_causal: bool = False, past_key_value=None, use_cache: bool = False
                ) -> Tuple[torch.Tensor, None]:
        attn_mask = None
        if is_causal:
            attn_mask = nn.Transformer.generate_square_subsequent_mask(
                x.size(1), device=x.device)
        out = self.attn(x, x, x, attn_mask=attn_mask,
                        key_padding_mask=key_padding_mask, need_weights=False)[0]
        return out, None


# --- registries + builders ---

SELF_ATTENTION_REGISTRY = {
    "rope": RoPESelfAttention,
    "sin": VanillaSelfAttention,
    "sinusoidal": VanillaSelfAttention,
    "learned": VanillaSelfAttention,
}

INPUT_POSITIONAL_REGISTRY = {
    "rope": lambda d_model, max_len, dropout: nn.Identity(),
    "sin": SinusoidalPositionalEncoding,
    "sinusoidal": SinusoidalPositionalEncoding,
    "learned": LearnedPositionalEncoding,
}


def build_self_attention(pos_enc: str, d_model: int, nhead: int, max_seq_len: int,
                         dropout: float = 0.0, batch_first: bool = True,
                         head_agg: str = "standard") -> nn.Module:
    """Construct the per-layer self-attention module for ``pos_enc``."""
    try:
        cls = SELF_ATTENTION_REGISTRY[pos_enc]
    except KeyError:
        raise ValueError(
            f"unknown pos_enc {pos_enc!r}; expected one of {sorted(SELF_ATTENTION_REGISTRY)}"
        )
    return cls(d_model, nhead, max_seq_len, dropout=dropout,
               batch_first=batch_first, head_agg=head_agg)


def build_input_positional(pos_enc: str, d_model: int, max_len: int = 5000,
                           dropout: float = 0.0) -> nn.Module:
    """Construct the model-level input positional module for ``pos_enc``.

    Returns ``nn.Identity`` for ``rope`` (position handled inside attention).
    """
    try:
        factory = INPUT_POSITIONAL_REGISTRY[pos_enc]
    except KeyError:
        raise ValueError(
            f"unknown pos_enc {pos_enc!r}; expected one of {sorted(INPUT_POSITIONAL_REGISTRY)}"
        )
    return factory(d_model, max_len, dropout)
