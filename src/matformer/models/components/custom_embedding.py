import torch
import torch.nn as nn
import math

# "standard" positional encoding

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, batch_first=False):
        super(PositionalEncoding, self).__init__()
        self.batch_first = batch_first
        # d_model is the feature dimension of the input to the transformer
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Adjust shape for batch_first or not
        if batch_first:
            pe = pe.unsqueeze(0) # Shape: (1, max_len, d_model)
        else:
            pe = pe.unsqueeze(0).transpose(0, 1) # Shape: (max_len, 1, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model) if batch_first
        if self.batch_first:
            x = x + self.pe[:, :x.size(1), :]
        else:
            x = x + self.pe[:x.size(0), :]
        return x
    
# RoPE implementation

def precompute_freq_cis(dim: int, end: int, theta: float = 10000.0):
    """
    Precomputes the frequency tensor for complex exponentials (cis).
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    # output shape: (end, dim // 2)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs) 
    return freqs_cis

def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    """
    Applies the Rotary Embedding to the query and key tensors.
    """
    # Reshape xq and xk to match the complex representation
    # Shape: (batch, seq_len, n_heads, head_dim // 2)
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # Reshape freqs_cis to broadcast: (1, seq_len, 1, head_dim // 2)
    freqs_cis = freqs_cis[0:xq.shape[1]].view(1, xq.shape[1], 1, xq.shape[-1] // 2)

    # Apply rotation via complex multiplication
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    
    return xq_out.type_as(xq), xk_out.type_as(xk)

# formula embedding for testing its contribution
class FormulaEmbedding(nn.Module):
    def __init__(self, d_model: int, formula_vocab_size: int, pad_token_id: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(formula_vocab_size, d_model, padding_idx=pad_token_id)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, formula_token_ids: torch.Tensor) -> torch.Tensor:
        # formula_token_ids: [B, max_formula_len]  torch.long
        # returns:           [B, max_formula_len, d_model]
        return self.norm(self.embedding(formula_token_ids))