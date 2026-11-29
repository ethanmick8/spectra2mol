import torch
import torch.nn as nn
import copy

from .positional import build_self_attention

# --- CUSTOM TRANSFORMER ENCODER INTERNALS ---

class CustomEncoderLayer(nn.Module):
    """
    A custom TransformerEncoderLayer with various (optional) architectural extensions.
    """
    def __init__(self, d_model: int, nhead: int, feed_forward: nn.Module,
                 dropout: float = 0.0, max_seq_len: int = 512,
                 pos_enc: str = "rope", batch_first: bool = True, **kwargs):
        super().__init__()

        self.pos_enc = pos_enc
        self.use_rope = pos_enc == "rope"

        # self-attention builder
        self.self_attn = build_self_attention(pos_enc, d_model, nhead, max_seq_len,
                                              dropout=dropout, batch_first=batch_first)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # FFN
        self.feed_forward = feed_forward
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, src, src_key_padding_mask=None, **kwargs):
        # self-attention block
        src2, _ = self.self_attn(src, key_padding_mask=src_key_padding_mask, is_causal=False)
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # FFN
        src2 = self.feed_forward(src)
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src
    
# --- nn.TransformerEncoder replacement ---
    
class CustomTransformerEncoder(nn.Module):
    """A custom nn.TransformerEncoder that allows for control of layer return"""
    def __init__(self, encoder_layer, num_layers, norm=None, 
                 return_all_layers=False, include_embed=False):
        super().__init__()
        # PyTorch internal layer duplication
        self.layers = nn.ModuleList([
            copy.deepcopy(encoder_layer) for _ in range(num_layers)
        ])
        self.num_layers = num_layers
        self.norm = norm
        self.return_all_layers = return_all_layers
        self.include_embed = include_embed

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=None):
        layer_outputs = []
        
        if self.return_all_layers and self.include_embed:
            layer_outputs.append(src)
            
        x = src
        
        # pass through each encoder layer
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=src_key_padding_mask, is_causal=is_causal)
            if self.return_all_layers:
                layer_outputs.append(x)
                
        if self.return_all_layers:
            return torch.stack(layer_outputs, dim=1)  # [B, L_layers, L_src, D]
        
        return x # default nn.TransformerEncoder behavior