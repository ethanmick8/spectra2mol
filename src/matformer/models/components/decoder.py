import torch
import torch.nn as nn

from .positional import build_self_attention

# --- CUSTOM TRANSFORMER LAYERS ---

class CustomDecoderLayer(nn.Module):
    """
    A custom TransformerDecoderLayer that can use MoE instead of a standard FFN.
    """
    def __init__(self, d_model: int, nhead: int, feed_forward: nn.Module,
                 dropout: float = 0.0, max_seq_len: int = 512,
                 pos_enc: str = "rope", batch_first: bool = True, **kwargs):
        super().__init__()

        self.pos_enc = pos_enc
        self.use_rope = pos_enc == "rope"

        # masked multi-head self-attention
        self.self_attn = build_self_attention(pos_enc, d_model, nhead, max_seq_len,
                                              dropout=dropout, batch_first=batch_first)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # encoder-decoder attention
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        self.need_weights: bool = False  # toggled True only during test/predict
        self.last_attn_weights = None
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.sa_gate = nn.Parameter(torch.zeros(d_model))

        # FFN (FFN | GLUFFN | MoEBlock)
        self.feed_forward = feed_forward
        self.dropout3 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        
    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                past_key_values=None, use_cache=False, **kwargs):

        # masked self-attention (causal). The attention strategy handles the causal
        # mask / RoPE KV-cache internally; new_kv is None on the non-cached paths
        tgt2, new_kv = self.self_attn(tgt, key_padding_mask=None, is_causal=True,
                                      past_key_value=past_key_values, use_cache=use_cache)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # encoder-decoder cross attention - NOT CAUSAL
        cross_out = self.cross_attn(query=tgt,
                              key=memory,
                              value=memory,
                              key_padding_mask=memory_key_padding_mask,
                              need_weights=self.need_weights,
                              average_attn_weights=True)
        self.last_attn_weights = cross_out[1]  # None when need_weights=False
        tgt = tgt + self.dropout2(cross_out[0])
        tgt = self.norm2(tgt)

        # FFN
        tgt2 = self.feed_forward(tgt)
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        if use_cache:
            return tgt, new_kv
        return tgt