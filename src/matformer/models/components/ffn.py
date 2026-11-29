import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

# --- Standard Feed-Forward ---

class FFN(nn.Module):
    """Canonical transformer feed-forward: down(act(up(x)))."""
    def __init__(self, d_model: int, dim_feedforward: int,
                 dropout: float = 0.0, activation: Optional[nn.Module] = None):
        super().__init__()
        self.up = nn.Linear(d_model, dim_feedforward)
        self.act = activation if activation is not None else nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.down = nn.Linear(dim_feedforward, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.drop(self.act(self.up(x))))

# --- GLU Feed-Forward ---

class GLUFFN(nn.Module):
    """SwiGLU feed-forward network: down(silu(gate(x)) * up(x))"""
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ffn)
        self.up_proj   = nn.Linear(d_model, d_ffn)
        self.down_proj = nn.Linear(d_ffn, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))