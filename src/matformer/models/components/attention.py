import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .custom_embedding import apply_rotary_emb, precompute_freq_cis

class RoPEMultiheadAttention(nn.Module):
    def __init__(self, d_model, n_head, max_seq_len, dropout=0.1, batch_first=True,
                 head_agg="standard"):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        freqs_cis = precompute_freq_cis(self.head_dim, max_seq_len)
        self.register_buffer("rope_freqs_cis", freqs_cis, persistent=False)
        self.batch_first = batch_first
        self.head_agg = head_agg
        
        # QKV projections
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        
        # dropout
        self.resid_dropout = nn.Dropout(dropout)
        self.dropout_p = dropout
        
        # LOSN head aggregation parameters
        if "losn" in head_agg:
            self.losn_weights = nn.Parameter(torch.ones(n_head))
        
    def forward(self, x, attn_mask=None, is_causal=True, export_weights=False,
                past_key_value=None, use_cache=False, position_offset=0):
        batch_size, seq_len, _ = x.shape

        # project
        qkv = self.qkv_proj(x)

        # split and permute
        qkv = qkv.view(batch_size, seq_len, 3, self.n_head, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2] # (B, L, H, D)

        # apply RoPE at the correct absolute positions
        freqs = self.rope_freqs_cis[position_offset:position_offset + seq_len]
        q, k = apply_rotary_emb(q, k, freqs)

        # transpose for SDPA: (B, H, L, D)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # concat with cached K, V from previous steps
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_kv = (k, v) if use_cache else None

        attn_weights = None
        if export_weights:
            # (B, H, L, D) @ (B, H, D, L) -> (B, H, L, L)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))

            if is_causal:
                # Create a causal mask if one isn't provided
                mask = torch.triu(torch.ones(seq_len, seq_len, device=q.device), diagonal=1).bool()
                scores.masked_fill_(mask, float('-inf'))
            elif attn_mask is not None:
                scores.masked_fill_(attn_mask == 0, float('-inf'))
            attn_weights = torch.softmax(scores, dim=-1)

        # with KV cache, causality is enforced by the cache (only past tokens are stored);
        # disable the causal flag so SDPA handles mixed q_len / k_len without complaints
        sdpa_is_causal = is_causal and not use_cache

        # scaled dot-product attention (SDPA)
        output = F.scaled_dot_product_attention(
            q, k, v, is_causal=sdpa_is_causal, attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0
        )

        if self.head_agg == "standard":
            # reassemble heads and project out
            output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)

        elif "losn" in self.head_agg:
            if "iowa" in self.head_agg:
                # compute per-head attention sharpness as inducing variable: [B, L, H]
                # mean of max attention weight per head — higher = more confident head
                head_confidence = attn_weights.max(dim=-1).values.mean(dim=-1).transpose(1, 2)  # [B, L, H]
                rank_order = head_confidence.argsort(dim=-1, descending=True)
            elif "l2normsort" in self.head_agg:
                output = output.transpose(1, 2).contiguous()          # [B, L, H, head_dim]
                head_norms = output.norm(dim=-1)                       # [B, L, H]
                rank_order = head_norms.argsort(dim=-1, descending=True)
            sorted_output = output.gather(
                2, rank_order.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
            )
            # apply LOSN rank weights across heads: w[r] * head_output[rank_r]
            # losn_weights: [H], sorted_output: [B, L, H, head_dim]
            aggregated = torch.einsum(
                "blhd,h->blhd", sorted_output, self.losn_weights
            ).contiguous().view(batch_size, seq_len, -1) # [B, L, D]                                                             # [B, L, D]
            output = aggregated
        res = self.resid_dropout(self.out_proj(output))

        if export_weights:
            return res, attn_weights
        if use_cache:
            return res, new_kv
        return res
    
class FuzzyCrossAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.1, head_agg="standard"):
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.d_model = d_model
        self.dropout_p = dropout
        self.head_agg = head_agg

        # QKV and output projections — same structure as nn.MultiheadAttention
        # but explicit so we control the forward pass
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.resid_dropout = nn.Dropout(dropout)

        # LOSN head aggregation parameters
        if "losn" in self.head_agg:
            #self.losn_weights = nn.Parameter(torch.ones(n_head))
            weights = torch.exp(-torch.arange(n_head).float() / n_head)
            weights = weights / weights.sum() * n_head  # keep same total scale as ones
            self.losn_weights = nn.Parameter(weights)

        self.last_attn_weights = None

    def forward(self, query, key, value,
                key_padding_mask=None,
                need_weights=False,
                average_attn_weights=True):
        """
        query: [B, L_tgt, D]  — decoder tokens
        key:   [B, L_src, D]  — encoder output
        value: [B, L_src, D]  — encoder output
        key_padding_mask: [B, L_src] bool, True = padding token to ignore
        """
        batch_size, tgt_len, _ = query.shape
        src_len = key.shape[1]

        # --- project Q, K, V ---
        q = self.q_proj(query)  # [B, L_tgt, D]
        k = self.k_proj(key)    # [B, L_src, D]
        v = self.v_proj(value)  # [B, L_src, D]

        # --- reshape to multi-head: [B, H, L, head_dim] ---
        def split_heads(t, seq_len):
            return t.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        q = split_heads(q, tgt_len)   # [B, H, L_tgt, head_dim]
        k = split_heads(k, src_len)   # [B, H, L_src, head_dim]
        v = split_heads(v, src_len)   # [B, H, L_src, head_dim]

        # --- build attn_mask from key_padding_mask ---
        # SDPA expects [B, H, L_tgt, L_src] or broadcastable
        attn_mask = None
        if key_padding_mask is not None:
            # [B, 1, 1, L_src] — broadcast across heads and tgt positions
            attn_mask = key_padding_mask[:, None, None, :].expand(
                batch_size, self.n_head, tgt_len, src_len
            )
            attn_mask = attn_mask.to(dtype=torch.bool)

        # output: [B, H, L_tgt, head_dim]
        attn_weights = None
        if self.head_agg == "losn_iowa":
            # manual attention — needed to get per-head sharpness as inducing variable
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attn_mask is not None:
                scores = scores.masked_fill(attn_mask, float('-inf'))
            attn_weights_full = torch.softmax(scores, dim=-1)  # [B, H, L_tgt, L_src]
            if self.training and self.dropout_p > 0:
                attn_weights_full = F.dropout(attn_weights_full, p=self.dropout_p)
            output = torch.matmul(attn_weights_full, v)        # [B, H, L_tgt, head_dim]

            # per-head sharpness: max attention weight averaged over query positions
            # [B, H, L_tgt, L_src] -> max over src -> [B, H, L_tgt] -> mean over tgt -> [B, H]
            head_sharpness = attn_weights_full.max(dim=-1).values.mean(dim=-1)  # [B, H]
            head_sharpness = torch.nan_to_num(head_sharpness, nan=0.0)
            if need_weights:
                attn_weights = attn_weights_full.mean(dim=1) if average_attn_weights \
                            else attn_weights_full
            self.last_attn_weights = attn_weights
        else:
            # --- scaled dot-product attention ---
            # cross-attention is never causal
            output = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False
            )
            
            # --- optional attention weight export ---
            if need_weights:
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                if attn_mask is not None:
                    scores = scores.masked_fill(attn_mask, float('-inf'))
                attn_weights = torch.softmax(scores, dim=-1)
                if average_attn_weights:
                    attn_weights = attn_weights.mean(dim=1)  # [B, L_tgt, L_src]
            self.last_attn_weights = attn_weights

        # --- head aggregation ---
        # [B, H, L_tgt, head_dim] -> [B, L_tgt, H, head_dim]
        output = output.transpose(1, 2).contiguous()

        if self.head_agg == "standard":
            output = output.view(batch_size, tgt_len, -1)  # [B, L_tgt, D]

        elif "losn" in self.head_agg:
            if "iowa" in self.head_agg:
                # head_sharpness: [B, H], use as inducing variable for rank order
                # unsqueeze to [B, L_tgt, H] by expanding over tgt positions
                sharpness = head_sharpness.unsqueeze(1).expand(-1, tgt_len, -1)  # [B, H, L_tgt]
                sharpness = sharpness.transpose(1, 2)                                  # [B, L_tgt, H]

                rank_order = sharpness.argsort(dim=-1, descending=True) 
            elif "l2normsort" in self.head_agg:
                # L2 norm sort — rank heads by output magnitude, intrinsic to outputs
                head_norms = output.norm(dim=-1)               # [B, L_tgt, H]
                rank_order = head_norms.argsort(dim=-1, descending=True)

            sorted_output = output.gather(
                2, rank_order.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
            )                                              # [B, L_tgt, H, head_dim]

            # scale each head by its rank weight, preserve head_dim, flatten to D
            output = torch.einsum(
                "blhd,h->blhd", sorted_output, self.losn_weights
            ).contiguous().view(batch_size, tgt_len, -1)  # [B, L_tgt, D]

        # --- output projection ---
        res = self.resid_dropout(self.out_proj(output))

        return res, attn_weights
    
### HELPERS ###
    
def create_padding_mask(tokens, pad_idx=0):
    """
    Creates a boolean mask where True indicates a Padding token.
    Shape: (Batch_Size, Seq_Len)
    """
    # tokens is the raw integer input, e.g., shape [32, 50]
    return (tokens == pad_idx)