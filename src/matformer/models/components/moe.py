import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math

from .chimp import Choquet_integral, Batched_Choquet_Integral, Batched_2Additive_Choquet
from .ffn import GLUFFN

try:
    # Triton variable-group grouped GEMM for the sparse path (CUDA only).
    from .grouped_gemm import grouped_mlp as grouped_mlp_triton
except Exception:
    grouped_mlp_triton = None

# --- Single Expert ---
# allows for architectural differentiation
    
class Expert(nn.Module):
    def __init__(self, d_model: int, d_ffn: int, glu: bool = False, style: str = "standard"):
        super().__init__()
        self.style = style
        self.d_ffn = d_ffn
        if style == "narrow":
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ffn // 2), 
                nn.GELU(),
                nn.Linear(d_ffn // 2, d_model)
            )
        elif style == "wide":
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ffn * 2), 
                nn.GELU(),
                nn.Linear(d_ffn * 2, d_model)
            )
        elif style == "glu":
            self.ffn = GLUFFN(d_model, d_ffn)
        elif style == "residual":
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ffn),
                nn.ReLU(),
                nn.Linear(d_ffn, d_model),
            )
            # near-zero init on the output projection so the expert starts
            # close to identity — prevents it dominating the gate early
            nn.init.normal_(self.ffn[-1].weight, std=0.02)
            nn.init.zeros_(self.ffn[-1].bias)
        elif style in ("silu", "tanh"):
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ffn),
                nn.SiLU() if style == "silu" else nn.Tanh(),
                nn.Linear(d_ffn, d_model)
            )
        elif style == "standard_gelu":
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ffn), 
                nn.GELU(),
                nn.Linear(d_ffn, d_model)
            )
        else:  # standard
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ffn), 
                nn.ReLU(),
                nn.Linear(d_ffn, d_model)
            )
            
    def output_proj_weight(self) -> torch.Tensor:
        if self.style == "glu":
            return self.ffn.down_proj.weight
        return self.ffn[-1].weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.style == "residual":
            return x + self.ffn(x)
        return self.ffn(x)
    
# ---------------------------------------------------------------------------
# Shared dispatch helper
# ---------------------------------------------------------------------------

def _dispatch_experts(
    flat_x: torch.Tensor,
    top_k_indices: torch.Tensor,
    experts: nn.ModuleList,
    buf_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Run each selected expert on its assigned tokens using the same
    scatter/gather pattern as standard_pass — one Python iteration per
    *expert* (not per rank x unique-id), which is O(num_experts) rather
    than O(top_k x num_unique_per_rank).

    Returns expert_outputs: [N, top_k, D]
    The slot at expert_outputs[n, r] holds the output of the expert that
    token n selected at rank r, preserving the gate-confidence ordering
    of top_k_indices (rank 0 = highest gate logit).
    """
    N = flat_x.size(0)
    D = flat_x.size(-1)
    K = top_k_indices.size(1)
    expert_outputs = torch.zeros(N, K, D, device=flat_x.device, dtype=buf_dtype)

    for i, expert in enumerate(experts):
        # token_indices: which tokens routed expert i at any rank
        # rank_indices:  which rank slot it occupies for those tokens
        token_indices, rank_indices = torch.where(top_k_indices == i)
        if token_indices.numel() > 0:
            expert_out = expert(flat_x[token_indices]).to(buf_dtype)
            expert_outputs[token_indices, rank_indices] = expert_out

    return expert_outputs

def _run_all_experts(
    flat_x: torch.Tensor,
    experts: nn.ModuleList,
    buf_dtype: torch.dtype,
) -> torch.Tensor:
    """
    Dense dispatch: run every expert on every token.
    Returns [N, E, D].  No topk, no index arithmetic.

    The order of experts in the output slot matches the order of `experts`
    (i.e. expert_outputs[:, i, :] is always expert i's output).  This is
    important for Choquet, where the fuzzy measure variables are tied to
    specific input positions — and for LOSN, where gate-confidence ordering
    is applied explicitly afterward.
    """
    outputs = torch.stack(
        [expert(flat_x).to(buf_dtype) for expert in experts],
        dim=1,
    )  # [N, E, D]
    return outputs


class FuzzyRouter(nn.Module):
    """Fuzzy C-Means membership router (after Deng et al., IEEE TFS 34(1), 2026, Eqs. 12-16).

    Tokens are projected to a low-dimensional routing embedding e = W_e x + b_e and
    compared with E learned expert prototypes p_k. The FCM membership of a token to
    expert k with fuzzifier m > 1 is

        u_k = 1 / sum_j (d_k / d_j)^(2 / (m - 1)),   d_k = ||e - p_k||,   sum_k u_k = 1,

    i.e. u = softmax(-(2 / (m - 1)) log d), computed here in log space. The returned
    logits are

        hybrid : r + alpha * log u     (r = the ordinary linear router, Eq. 15)
        pure   :     alpha * log u     (membership-only gate)

    with alpha = exp(log_alpha) learnable. The caller applies the same topk / softmax as
    for the crisp gate, so softmax(logits) is proportional to exp(r) * u^alpha (hybrid)
    or u^alpha (pure). Hybrid nests the crisp router: alpha -> 0 recovers it exactly.

    Deviations from the paper, for per-token routing in a transformer FFN: prototypes are
    fixed learned parameters (the paper regenerates them from each image's global
    descriptor), with a learnable per-prototype scale in place of the input-conditioned
    tanh scale; the paper's temperature T is omitted because the linear router's weights
    and alpha already absorb it.
    """

    def __init__(self, in_dim: int, num_experts: int, dim: int = 64, m: float = 2.0,
                 mode: str = "hybrid", orthogonal: bool = True, alpha_init: float = 1.0):
        super().__init__()
        if mode not in ("hybrid", "pure"):
            raise ValueError(f"fuzzy gate mode must be 'hybrid' or 'pure', got {mode!r}")
        if m <= 1.0:
            raise ValueError(f"fuzzifier m must be > 1, got {m}")
        if orthogonal and dim < num_experts:
            raise ValueError(f"orthogonal prototypes need fuzzy_dim ({dim}) >= num_experts ({num_experts})")
        self.mode = mode
        self.orthogonal = orthogonal
        self.q = 2.0 / (m - 1.0)                     # membership exponent
        self.embed = nn.Linear(in_dim, dim)          # routing embedding (Eq. 7)
        self.prototypes = nn.Parameter(torch.randn(num_experts, dim))
        self.proto_scale = nn.Parameter(torch.ones(num_experts))
        self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha_init)))
        self.linear = nn.Linear(in_dim, num_experts) if mode == "hybrid" else None

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def expert_prototypes(self) -> torch.Tensor:
        """[E, dim] prototypes; QR-orthonormalised rows when orthogonal (Eq. 9)."""
        P = self.prototypes
        if self.orthogonal:
            Q, R = torch.linalg.qr(P.T)              # [dim, E]
            # fix QR's sign ambiguity so each prototype keeps its own direction
            P = (Q * torch.sign(torch.diagonal(R)).masked_fill(torch.diagonal(R) == 0, 1.0)).T
        return P * self.proto_scale.unsqueeze(-1)

    def log_membership(self, x: torch.Tensor) -> torch.Tensor:
        """log u [N, E] (fp32; rows logsumexp to 0)."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            e = self.embed(x.float())                                        # [N, dim]
            P = self.expert_prototypes().float()                             # [E, dim]
            sq = (e.pow(2).sum(-1, keepdim=True) - 2 * e @ P.T
                  + P.pow(2).sum(-1)).clamp_min(0)                           # [N, E] squared distance
            # -q log d = -(q/2) log d^2 ; eps keeps a token sitting on a prototype finite
            return F.log_softmax(-0.5 * self.q * torch.log(sq + 1e-6), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.alpha * self.log_membership(x)
        if self.linear is not None:
            logits = self.linear(x).float() + logits
        return logits


def _batched_ffn_standard(
    flat_x: torch.Tensor,
    W1: torch.Tensor, b1: torch.Tensor,
    W2: torch.Tensor, b2: torch.Tensor,
) -> torch.Tensor:
    """Two batched GEMMs for E homogeneous standard (ReLU) experts.

    W1 : [E, F, D]  (stacked ffn[0].weight — shape [F, D] per expert)
    b1 : [E, F]
    W2 : [E, D, F]  (stacked ffn[2].weight — shape [D, F] per expert)
    b2 : [E, D]
    Returns [N, E, D].

    Uses F.linear + torch.bmm rather than torch.einsum.  This matters under
    autocast (16-mixed): einsum is NOT on autocast's lower-precision cast list,
    so 'nd,efd->nef' ran the projections in fp32 with no tensor cores — making
    this "batched" path slower per-FLOP than the naive per-expert nn.Linear
    loop it replaced.  F.linear and bmm ARE autocast ops, so inputs/weights are
    cast to the fp16/bf16 compute dtype and tensor-core kernels run, exactly
    like the equivalent (parameter-matched) dense FFN.
    """
    E, F_dim, D = W1.shape
    # Up-projection collapses to a single [N, D] x [D, E*F] GEMM.
    h = F.linear(flat_x, W1.reshape(E * F_dim, D), b1.reshape(E * F_dim))
    h = F.relu(h).view(-1, E, F_dim)                        # [N, E, F]
    # Down-projection: per-expert batched matmul [N, F] x [F, D] -> [N, D].
    out = torch.bmm(h.transpose(0, 1), W2.transpose(1, 2))  # [E, N, D]
    return out.transpose(0, 1) + b2                          # [N, E, D]


# --- MoE Router ---

class MoEBlock(nn.Module):
    """
    Mixture of Experts layer — drop-in replacement for the Transformer FFN.

    Every variant routes each token to K of E experts (K == E: dense, all experts run)
    and then aggregates the K expert output vectors v_1..v_K in R^D.

    expert_logic (the aggregator)
    -----------------------------
    "standard" : linear convex sum (LCS) — sum_k p_k v_k with p = softmax of the top-k
                 gate logits (canonical sparse MoE).
    "owa"      : token-agnostic softmax rank weights over the gate-ordered top-k.
    "losn"     : induced OWA / induced LOSN (default fuzzy aggregator). Whole expert
                 vectors are ordered by an order-inducing variable — output L2 norm
                 (l2_rank=True) or gate confidence — and combined with one learned
                 rank-weight vector w in R^K shared across features, plus a scalar
                 bias: y = sum_k w_k v_sigma(k) + b. Linear for a fixed ordering; the
                 nonlinearity is the content-dependent assignment of weights to experts.
    "elos"     : coordinate-wise ELOS (extended LOSN). Each feature d is sorted
                 independently across the K experts and combined with its own rank
                 weights W[:, d]: y_d = sum_k W_kd v_(k),d + b_d, where v_(k),d is the
                 k-th largest value of feature d. Outputs can mix features from
                 different experts (W[:, d] = (1, 0, ...) is a per-feature max).
    "chimp"    : induced 2-additive Choquet integral. Expert vectors are placed in rank
                 slots by the order-inducing variable (as in "losn"); per feature, the
                 Möbius-form 2-additive Choquet integral is taken over the K slot values,
                 which are NOT sorted by value, so each min() is a genuine non-additive
                 interaction between rank positions. Measures are shared per group of
                 chimp_group_size features.
    "chimp_id" : identity-indexed 2-additive Choquet integral over all E named experts
                 (requires top_k == num_experts). No ordering: criterion e is expert e, so
                 interaction coefficients describe specific expert pairs.

    Router learning
    ---------------
    topk / argsort carry no gradient. For the fuzzy aggregators the router therefore
    only learns when gate_scale=True (expert outputs are scaled by their gate
    probabilities before aggregation) or, for sparse routing, through the
    load-balancing aux loss. A configuration in which the gate selects or orders
    experts but receives no gradient (a frozen random router, i.e. hash-style routing)
    is rejected by the parent model unless allow_frozen_router=True (ablation only).
    """
    FUZZY_LOGICS = ("losn", "elos", "chimp", "chimp_id")

    def __init__(self, d_model: int, d_ffn: int, num_experts: int,
                 top_k: int, expert_logic="standard", glu: bool = False,
                 styles: list = ["standard"], num_encoder_layers: int = 0,
                 homogeneous: bool = False, expert_widths: Optional[list] = None,
                 l2_rank: bool = False, gate_scale: bool = True,
                 allow_frozen_router: bool = False,
                 expert_dropout: float = 0.0, aggregator_trainable: bool = True,
                 chimp_group_size: int = 64, chimp_additive: bool = False,
                 chimp_init: str = "random", chimp_pair_l1: float = 0.0,
                 gate_type: str = "linear", fuzzy_mode: str = "hybrid", fuzzy_dim: int = 64,
                 fuzzy_m: float = 2.0, fuzzy_orthogonal: bool = True,
                 fuzzy_alpha_init: float = 1.0):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_logic = expert_logic # the AGGREGATOR
        self.l2_rank = l2_rank       # order-inducing variable: output L2 norm instead of gate confidence
        self.gate_scale = gate_scale  # scale expert outputs by gate_probs before combination
        self.allow_frozen_router = allow_frozen_router
        self.chimp_pair_l1 = chimp_pair_l1
        # dropout on the expert output vectors [N, K, D] (training only), applied before aggregation
        # (standard/owa: grouped experts only)
        self.expert_dropout = nn.Dropout(expert_dropout) if expert_dropout > 0 else None
        self.num_encoder_layers = num_encoder_layers
        self._homogeneous = homogeneous  # enables batched GEMM dispatch path
        # Grouped-experts fast path: when experts are identical-sized (homogeneous),
        # store the expert weights as stacked leaf Parameters and run batched / grouped
        # GEMMs. This avoids re-stacking the weights out of an nn.ModuleList every
        # forward (which also defeated autocast's fp16 weight cache).
        # (ReLU experts only: the batched kernels hard-code the standard expert)
        styles = list(styles) if not glu else ["glu"]  # legacy checkpoint compatibility
        self._grouped = homogeneous and expert_widths is None and set(styles) == {"standard"}
        # Load-balancing aux loss is only worth computing when it is weighted
        # into the total loss. The parent model disables this when its
        # moe_aux_loss_weight == 0 (see BaseSmilesTransformer.__init__).
        self._aux_loss_enabled = True
        self._enc_signal: Optional[torch.Tensor] = None
        # When num_encoder_layers > 0 the gate sees [token_state ‖ enc_layer_weights]
        gate_in_dim = d_model + num_encoder_layers
        # the ROUTER. gate_type="linear": crisp linear gate (self.gate).
        # gate_type="fuzzy": FCM membership router (self.fuzzy_gate); everything downstream
        # of the logits (topk, softmax, aggregation, aux loss) is unchanged.
        self.gate_type = gate_type
        if gate_type == "linear":
            self.gate = nn.Linear(gate_in_dim, num_experts)
            self.fuzzy_gate = None
        elif gate_type == "fuzzy":
            self.gate = None
            self.fuzzy_gate = FuzzyRouter(gate_in_dim, num_experts, dim=fuzzy_dim, m=fuzzy_m,
                                          mode=fuzzy_mode, orthogonal=fuzzy_orthogonal,
                                          alpha_init=fuzzy_alpha_init)
        else:
            raise ValueError(f"Invalid gate_type: {gate_type!r} (linear | fuzzy)")
        # EXPERT CONSTRUCTION
        # expert_widths: explicit per-expert d_ffn (overrides d_ffn / homogeneous)
        # homogeneous=True: all experts identical size (ablation / parameter-matched baselines)
        # homogeneous=False: linear spread of ±50% around d_ffn (default design)
        # styles: per-expert architecture, cycled over the experts
        if expert_widths is not None:
            if len(expert_widths) != num_experts:
                raise ValueError(f"expert_widths has {len(expert_widths)} entries for {num_experts} experts")
            ffn_dims = [int(d) for d in expert_widths]
        elif homogeneous:
            ffn_dims = [d_ffn] * num_experts
        else:
            spread = 0.5  # fraction of d_ffn as total range
            step = int(d_ffn * spread / (num_experts - 1))
            ffn_dims = [d_ffn - (num_experts // 2) * step + i * step
                        for i in range(num_experts)]
        # clamp so nothing goes below a minimum viable size (applies to both modes)
        min_ffn = max(d_model // 4, 64)
        ffn_dims = [max(min_ffn, d) for d in ffn_dims]
        if self._grouped:
            # Stacked leaf Parameters [E, ...].  Initialise from per-expert nn.Linear
            # so the init distribution exactly matches the heterogeneous ModuleList path.
            F = ffn_dims[0]  # homogeneous → all equal
            ups   = [nn.Linear(d_model, F) for _ in range(num_experts)]
            downs = [nn.Linear(F, d_model) for _ in range(num_experts)]
            self.gW1 = nn.Parameter(torch.stack([l.weight.detach().clone() for l in ups]))    # [E, F, D]
            self.gb1 = nn.Parameter(torch.stack([l.bias.detach().clone()   for l in ups]))    # [E, F]
            self.gW2 = nn.Parameter(torch.stack([l.weight.detach().clone() for l in downs]))  # [E, D, F]
            self.gb2 = nn.Parameter(torch.stack([l.bias.detach().clone()   for l in downs]))  # [E, D]
            self.experts = None
        else:
            self.experts = nn.ModuleList([
                Expert(d_model, d, style=styles[i % len(styles)]) for i, d in enumerate(ffn_dims)
            ])
        self.expert_ffn_dims = ffn_dims
        self.current_aux_loss = None
        self.last_indices: Optional[torch.Tensor] = None
        self.last_expert_outputs: Optional[torch.Tensor] = None
        

        # AGGREGATION modes - expert_logic
        if expert_logic == "standard":
            pass
        elif expert_logic == "owa":
            self.owa_weights = nn.Parameter(torch.ones(top_k))
        elif expert_logic == "losn":
            # Rank weights: w[k] multiplies the expert ranked k-th by the order-inducing variable
            self.losn_weights = nn.Parameter(torch.ones(top_k))
            self.bias = nn.Parameter(torch.zeros(1))
        elif expert_logic == "elos":
            # Per-feature rank weights: W[k, d] multiplies the k-th largest value of feature d
            self.losn_weights = nn.Parameter(torch.ones(top_k, d_model))
            self.bias = nn.Parameter(torch.zeros(d_model))
        elif expert_logic in ("chimp", "chimp_id"):
            if expert_logic == "chimp_id" and top_k != num_experts:
                raise ValueError("chimp_id (identity-indexed Choquet over named experts) "
                                 "requires dense routing: top_k == num_experts")
            # Grouped measures: d_model features are split into G groups, each with its
            # own 2-additive measure over the K criteria (rank slots or named experts).
            if d_model % chimp_group_size != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by chimp_group_size ({chimp_group_size})")
            self.chimp_group_size = chimp_group_size
            self.num_chimp_groups = d_model // chimp_group_size
            self.batched_aggregator = Batched_2Additive_Choquet(
                N_in=self.top_k,
                num_groups=self.num_chimp_groups,
                additive=chimp_additive,
                init=chimp_init,
            )
        else:
            raise ValueError(f"Invalid expert_logic: {expert_logic!r}")
        if not aggregator_trainable:
            # Fixed aggregator control: losn/elos stay at init (unit rank weights, zero bias),
            # so with gate_scale=False the block is the plain sum of experts — for K == E
            # exactly a dense FFN of width E * d_ffn.
            if expert_logic not in ("losn", "elos"):
                raise ValueError("aggregator_trainable=False is only defined for losn/elos")
            self.losn_weights.requires_grad_(False)
            self.bias.requires_grad_(False)

    # -----------------------------------------------------------------------
    # Checkpoint compatibility
    # -----------------------------------------------------------------------

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Migrate legacy ModuleList checkpoints into the grouped layout.

        Old checkpoints stored each expert as experts.{i}.ffn.{0,2}.{weight,bias}.
        When this block now uses the grouped fast path, stack those into the
        gW1/gb1/gW2/gb2 leaf Parameters so existing checkpoints still load.
        """
        if self._grouped and (prefix + "experts.0.ffn.0.weight") in state_dict:
            E = self.num_experts
            def _stack(sub):
                return torch.stack([state_dict.pop(prefix + f"experts.{i}.{sub}")
                                    for i in range(E)])
            state_dict[prefix + "gW1"] = _stack("ffn.0.weight")
            state_dict[prefix + "gb1"] = _stack("ffn.0.bias")
            state_dict[prefix + "gW2"] = _stack("ffn.2.weight")
            state_dict[prefix + "gb2"] = _stack("ffn.2.bias")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    # -----------------------------------------------------------------------
    # Encoder-conditioned gate input
    # -----------------------------------------------------------------------

    def _gate_input(self, flat_x: torch.Tensor) -> torch.Tensor:
        """Build gate input, optionally appending encoder layer-weight signal.

        flat_x       : [N, D]  where N = B * L_seq
        _enc_signal  : [B, L_layers] set by BaseSmilesTransformer before decode

        When num_encoder_layers == 0 or signal is absent, returns flat_x unchanged.
        Gradients flow back through _enc_signal into FuzzyEncoderFusion so the
        encoder learns to surface routing-informative layer-weight patterns.
        """
        if self.num_encoder_layers == 0 or self._enc_signal is None:
            return flat_x
        N, D = flat_x.shape
        B = self._enc_signal.size(0)
        L = N // B
        # [B, L_layers] → [B, L, L_layers] → [N, L_layers]
        enc = self._enc_signal.unsqueeze(1).expand(-1, L, -1).reshape(N, self.num_encoder_layers)
        return torch.cat([flat_x, enc.to(flat_x.dtype)], dim=-1)

    def _gate_logits(self, flat_x: torch.Tensor) -> torch.Tensor:
        """Router logits [N, E] from the crisp linear gate or the fuzzy membership gate."""
        gx = self._gate_input(flat_x)
        if self.fuzzy_gate is None:
            return self.gate(gx)
        logits = self.fuzzy_gate(gx)
        # match the crisp gate's output dtype (autocast dtype under AMP) so downstream is unchanged
        out_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else flat_x.dtype
        return logits.to(out_dtype)

    # -----------------------------------------------------------------------
    # Batched GEMM dispatch (homogeneous experts only)
    # -----------------------------------------------------------------------

    def _run_experts_batched(self, flat_x: torch.Tensor, buf_dtype: torch.dtype) -> torch.Tensor:
        """Dense batched GEMM over the stacked (grouped) expert weights → [N, E, D].

        Reads the leaf Parameters directly (no per-forward re-stacking out of a
        ModuleList), so autocast can cache the fp16 weight cast.  Equal-sized groups
        (dense, top_k == num_experts) → cuBLAS batched GEMM is already optimal.
        """
        return _batched_ffn_standard(flat_x, self.gW1, self.gb1, self.gW2, self.gb2).to(buf_dtype)

    def _grouped_mlp(self, x_sorted: torch.Tensor, group_sizes: torch.Tensor) -> torch.Tensor:
        """up → relu → down for tokens already sorted into contiguous per-expert
        groups.  x_sorted: [T, D]; group_sizes: [E] (sum == T).  Returns [T, D].

        Uses the Triton variable-group grouped GEMM when available on CUDA; falls
        back to a per-group cuBLAS loop otherwise (CPU, or Triton unavailable).
        """
        if x_sorted.is_cuda and grouped_mlp_triton is not None:
            return grouped_mlp_triton(x_sorted, self.gW1, self.gb1, self.gW2, self.gb2, group_sizes)
        if x_sorted.is_cuda and not getattr(MoEBlock, "_warned_fallback", False):
            MoEBlock._warned_fallback = True
            print("[MoEBlock] WARNING: Triton unavailable (see grouped_gemm import error); sparse "
                  "experts use the slower per-expert cuBLAS loop.")
        # Fallback: per-group loop on contiguous slices (no scatter/sync per expert)
        sizes = group_sizes.tolist()
        outs = []
        start = 0
        for e, m in enumerate(sizes):
            if m == 0:
                continue
            xe = x_sorted[start:start + m]
            he = F.relu(F.linear(xe, self.gW1[e], self.gb1[e]))
            outs.append(F.linear(he, self.gW2[e], self.gb2[e]))
            start += m
        return torch.cat(outs, dim=0) if outs else x_sorted.new_zeros(0, x_sorted.size(-1))

    def _grouped_sparse_dispatch(self, flat_x: torch.Tensor, top_k_indices: torch.Tensor,
                                 buf_dtype: torch.dtype) -> torch.Tensor:
        """Sparse dispatch over grouped experts → [N, K, D].

        Sorts the N·K (token, rank) assignments by expert into contiguous groups,
        runs one grouped MLP, and scatters results back to their rank slots — the
        slot convention matches _dispatch_experts (slot r = the expert token n
        selected at gate-rank r).
        """
        N, K = top_k_indices.shape
        D = flat_x.size(-1)
        dev = flat_x.device
        flat_expert = top_k_indices.reshape(-1)                                  # [N*K]
        token_of = torch.arange(N, device=dev).repeat_interleave(K)              # [N*K]
        order = torch.argsort(flat_expert)                                       # group by expert
        x_sorted = flat_x[token_of[order]]                                       # [N*K, D]
        group_sizes = torch.bincount(flat_expert, minlength=self.num_experts)    # [E]
        y_sorted = self._grouped_mlp(x_sorted, group_sizes).to(buf_dtype)        # [N*K, D]
        out = torch.empty(N * K, D, device=dev, dtype=buf_dtype)
        out[order] = y_sorted
        return out.view(N, K, D)

    # -----------------------------------------------------------------------
    # Router diagnostics (checked by the parent model at construction)
    # -----------------------------------------------------------------------

    def gate_controls_output(self) -> bool:
        """True when the gate decides which experts run or how they are ordered."""
        if self.top_k < self.num_experts:
            return True  # top-k selection
        if self.expert_logic in ("standard", "owa"):
            return True
        return self.expert_logic in ("losn", "chimp") and not self.l2_rank  # gate-induced order

    def router_receives_gradient(self, aux_loss_applied: bool) -> bool:
        """True when the task loss (or the aux loss) produces a gradient on gate.weight."""
        if self.expert_logic == "standard":
            return True  # softmax mixing weights
        if self.expert_logic in self.FUZZY_LOGICS and self.gate_scale:
            return True
        return aux_loss_applied and self.top_k < self.num_experts

    def regularization_loss(self) -> Optional[torch.Tensor]:
        """Weighted L1 on the Choquet interaction coefficients (None when inactive)."""
        if (self.chimp_pair_l1 > 0 and self.expert_logic in ("chimp", "chimp_id")
                and not self.batched_aggregator.additive):
            return self.chimp_pair_l1 * self.batched_aggregator.regularization_loss()
        return None

    # -----------------------------------------------------------------------
    # Forward dispatch
    # -----------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.expert_logic in ("losn", "elos"):
            return self.losn_pass(x)
        elif self.expert_logic in ("chimp", "chimp_id"):
            return self.chimp_pass(x)
        else: # standard or OWA
            return self.standard_pass(x)

    def _route_and_run(self, flat_x: torch.Tensor, buf_dtype: torch.dtype):
        """Route tokens and run the selected experts.

        Returns (gate_logits [N, E], gate_probs [N, K], top_k_indices [N, K] or None,
        expert_outputs [N, K, D]). Slot order: dense (K == E) → expert index order;
        sparse → gate-confidence order (torch.topk returns descending logits).
        """
        gate_logits = self._gate_logits(flat_x)                            # [N, E]
        if self.num_experts == self.top_k:  # dense: all experts active
            input_logits, top_k_indices = gate_logits, None
        else:                               # sparse: gate selects top-K
            input_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)  # [N, K]
        gate_probs = F.softmax(input_logits, dim=-1)                                   # [N, K]

        # Dense: grouped → one batched GEMM; heterogeneous → per-expert loop.
        # Sparse: grouped → token-sorted grouped GEMM; else per-expert scatter loop.
        if top_k_indices is None:
            if self._grouped:
                expert_outputs = self._run_experts_batched(flat_x, buf_dtype)           # [N, E, D]
            else:
                expert_outputs = _run_all_experts(flat_x, self.experts, buf_dtype)      # [N, E, D]
        elif self._grouped:
            expert_outputs = self._grouped_sparse_dispatch(flat_x, top_k_indices, buf_dtype)
        else:
            expert_outputs = _dispatch_experts(flat_x, top_k_indices, self.experts, buf_dtype)
        if self.expert_dropout is not None:
            expert_outputs = self.expert_dropout(expert_outputs)
        return gate_logits, gate_probs, top_k_indices, expert_outputs

    def _induced_order(self, expert_outputs: torch.Tensor, gate_probs: torch.Tensor):
        """Rank order of the K slots by the order-inducing variable.

        rank_order[n, k] = slot ranked k-th (descending output L2 norm when l2_rank,
        else gate confidence). None means the slots are already in rank order (sparse
        topk output without l2 re-ranking).
        """
        if self.l2_rank:
            return expert_outputs.norm(dim=-1).argsort(dim=-1, descending=True)        # [N, K]
        if self.num_experts == self.top_k:  # dense: slots are in expert-index order
            return gate_probs.argsort(dim=-1, descending=True)
        return None

    def _bookkeep(self, flat_x, gate_logits, top_k_indices, rank_order, capture):
        """Aux load-balancing loss (sparse only) and routing buffers for the loggers."""
        if top_k_indices is None:
            self.current_aux_loss = torch.tensor(0.0, device=flat_x.device)
            self.last_indices = rank_order if capture else None
            return
        if self._aux_loss_enabled:
            self.current_aux_loss = self.p_penalty_loss(
                F.softmax(gate_logits, dim=-1), top_k_indices, self.num_experts
            )
        else:
            self.current_aux_loss = None
        if capture:
            self.last_indices = (top_k_indices.gather(1, rank_order)
                                 if rank_order is not None else top_k_indices)
        else:
            self.last_indices = None

    # -----------------------------------------------------------------------
    # standard / OWA
    # -----------------------------------------------------------------------
        
    def standard_pass(self, x: torch.Tensor) -> torch.Tensor:
        """Handles regular gating or OWA tweak"""
        flat_x = x.view(-1, x.size(-1))
        buf_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else flat_x.dtype
        N = flat_x.size(0)
        D = flat_x.size(-1)

        gate_logits = self._gate_logits(flat_x)                     # [N, E]
        weights, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)

        if self.expert_logic == "standard":
            weights = F.softmax(weights, dim=-1)          # [N, K]
        elif self.expert_logic == "owa":
            weights = F.softmax(self.owa_weights, dim=-1) # [K]
        else:
            raise ValueError(f"Invalid expert_logic: {self.expert_logic!r}")

        if self._grouped:
            # Grouped experts: dense → batched GEMM then select top-K; sparse →
            # token-sorted grouped GEMM. Both yield [N, K, D] in gate-rank order.
            if self.num_experts == self.top_k:
                all_expert_out = self._run_experts_batched(flat_x, buf_dtype)     # [N, E, D]
                expert_output_buf = all_expert_out.gather(
                    1, top_k_indices.unsqueeze(-1).expand(-1, -1, D)
                )                                                                 # [N, K, D]
            else:
                expert_output_buf = self._grouped_sparse_dispatch(
                    flat_x, top_k_indices, buf_dtype)                            # [N, K, D]
            if self.expert_dropout is not None:
                expert_output_buf = self.expert_dropout(expert_output_buf)
            if self.expert_logic == "standard":
                final_output = (expert_output_buf * weights.unsqueeze(-1)).sum(dim=1)
            else:  # owa: rank weight is token-agnostic
                final_output = (expert_output_buf * weights.view(1, -1, 1)).sum(dim=1)
        else:
            # Heterogeneous: loop per expert, scatter-add.
            final_output = torch.zeros(flat_x.shape, device=flat_x.device, dtype=buf_dtype)
            expert_output_buf = torch.zeros(N, self.top_k, D, device=flat_x.device, dtype=buf_dtype)
            for i, expert in enumerate(self.experts):
                token_indices, rank_indices = torch.where(top_k_indices == i)
                if token_indices.numel() > 0:
                    expert_out = expert(flat_x[token_indices])
                    expert_output_buf[token_indices, rank_indices] = expert_out.to(buf_dtype)
                    if self.expert_logic == "standard":
                        weighted_out = expert_out * weights[token_indices, rank_indices].unsqueeze(1)
                    else:
                        weighted_out = expert_out * weights[rank_indices].unsqueeze(1)
                    final_output.index_add_(0, token_indices, weighted_out.to(buf_dtype))

        if self._aux_loss_enabled:
            self.current_aux_loss = self.p_penalty_loss(
                F.softmax(gate_logits, dim=-1), top_k_indices, self.num_experts
            )
        else:
            self.current_aux_loss = None
        if not self.training:  # routing buffers feed only the val/test loggers
            self.last_indices = top_k_indices
            self.last_expert_outputs = expert_output_buf.detach()
        else:
            self.last_indices = None
            self.last_expert_outputs = None
        return final_output.view(x.shape)
    
    # -----------------------------------------------------------------------
    # Induced LOSN ("losn") and coordinate-wise ELOS ("elos")
    # -----------------------------------------------------------------------

    def losn_pass(self, x: torch.Tensor) -> torch.Tensor:
        flat_x = x.view(-1, x.size(-1))
        buf_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else flat_x.dtype
        capture = not self.training  # routing buffers feed only the val/test loggers

        gate_logits, gate_probs, top_k_indices, expert_outputs = self._route_and_run(flat_x, buf_dtype)
        self.last_expert_outputs = expert_outputs.detach() if capture else None

        if self.expert_logic == "losn":
            # Induced OWA: one ordering per token from the order-inducing variable.
            # Fold sort + gather + gate-scale + rank-weight into a per-slot scalar
            # weight a[n,k], so we never materialise a [N, K, D] sorted/scaled tensor.
            # Identical to: einsum('nkd,k->nd', gather(expert_outputs, rank_order) * gate, w)
            rank_order = self._induced_order(expert_outputs, gate_probs)
            Keff = expert_outputs.size(1)
            lw = self.losn_weights.to(expert_outputs.dtype)
            if rank_order is not None:
                # a[n, rank_order[n,k]] = losn_weights[k]  (inverse permutation)
                a = torch.empty(expert_outputs.size(0), Keff,
                                device=flat_x.device, dtype=expert_outputs.dtype)
                a.scatter_(1, rank_order, lw.expand(expert_outputs.size(0), Keff))
            else:
                a = lw.unsqueeze(0).expand(expert_outputs.size(0), Keff)
            if self.gate_scale:
                a = a * gate_probs.to(a.dtype)
            # [N, 1, K] x [N, K, D] -> [N, 1, D]
            combined = torch.bmm(a.unsqueeze(1), expert_outputs).squeeze(1)
        else:
            # Coordinate-wise ELOS: every feature is sorted independently across experts,
            # so no single expert ordering exists (rank_order stays None).
            rank_order = None
            inputs = expert_outputs * gate_probs.unsqueeze(-1).to(expert_outputs.dtype) \
                if self.gate_scale else expert_outputs
            sorted_vals = inputs.sort(dim=1, descending=True).values                  # [N, K, D]
            combined = torch.einsum("nkd,kd->nd", sorted_vals,
                                    self.losn_weights.to(sorted_vals.dtype))
        final_output = combined + self.bias.to(combined.dtype)

        self._bookkeep(flat_x, gate_logits, top_k_indices, rank_order, capture)
        return final_output.view(x.shape)

    # -----------------------------------------------------------------------
    # 2-additive Choquet: induced rank slots ("chimp") or named experts ("chimp_id")
    # -----------------------------------------------------------------------

    def chimp_pass(self, x: torch.Tensor) -> torch.Tensor:
        flat_x = x.view(-1, x.size(-1))
        N = flat_x.size(0)
        D = flat_x.size(-1)
        buf_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else flat_x.dtype
        capture = not self.training  # routing buffers feed only the val/test loggers

        gate_logits, gate_probs, top_k_indices, expert_outputs = self._route_and_run(flat_x, buf_dtype)
        self.last_expert_outputs = expert_outputs.detach() if capture else None

        inputs = expert_outputs * gate_probs.unsqueeze(-1).to(expert_outputs.dtype) \
            if self.gate_scale else expert_outputs                                    # [N, K, D]
        if self.expert_logic == "chimp":
            # criteria = induced rank slots; values within a slot stay unsorted per feature
            rank_order = self._induced_order(expert_outputs, gate_probs)
            if rank_order is not None:
                inputs = inputs.gather(1, rank_order.unsqueeze(-1).expand(-1, -1, D))
        else:
            # criteria = named experts: dense slots are already in expert-index order
            rank_order = None

        # --- grouped Choquet integral over the K criteria ---
        G = self.num_chimp_groups
        grouped_inputs = inputs.transpose(1, 2).reshape(N, G, D // G, self.top_k)     # [N, G, g, K]
        final_output = self.batched_aggregator(grouped_inputs).reshape(N, D)

        self._bookkeep(flat_x, gate_logits, top_k_indices, rank_order, capture)
        return final_output.view(x.shape)

    def diversity_loss(self) -> torch.Tensor:
        """Mean squared pairwise cosine similarity of output-projection weights.

        Penalises alignment between expert weight matrices so each expert is
        encouraged to span a distinct subspace of the output space.

        Uniform styles: single Gram-matrix multiply over flattened weights —
        O(E^2 * D*F) with one matmul.

        Mixed styles: pairwise Frobenius cosine similarity via
        ||W_i^T W_j||_F / (||W_i||_F * ||W_j||_F), which is bounded in [0,1]
        by Cauchy-Schwarz and handles different intermediate dimensions.
        """
        if self._grouped:
            # Stacked output-projection weights [E, D, F] → flatten per expert.
            W = F.normalize(self.gW2.flatten(1), dim=-1)              # [E, D*F]
            G = W @ W.T                                               # [E, E]
            E = G.size(0)
            mask = ~torch.eye(E, dtype=torch.bool, device=G.device)
            return G[mask].pow(2).mean()

        weights = [e.output_proj_weight() for e in self.experts]  # [D, F_i] each

        # Fast path: all experts share the same projection shape
        shapes = [w.shape for w in weights]
        if len(set(shapes)) == 1:
            W = torch.stack([w.flatten() for w in weights])       # [E, D*F]
            W = F.normalize(W, dim=-1)
            G = W @ W.T                                            # [E, E]
            E = G.size(0)
            mask = ~torch.eye(E, dtype=torch.bool, device=G.device)
            return G[mask].pow(2).mean()

        # Mixed shapes: pairwise Frobenius cosine similarity
        E = len(weights)
        norms = [w.norm() for w in weights]
        total = weights[0].new_tensor(0.0)
        for i in range(E):
            for j in range(i + 1, E):
                cross = weights[i].T @ weights[j]                  # [F_i, F_j]
                sim = cross.norm() / (norms[i] * norms[j]).clamp(min=1e-8)
                total = total + sim.pow(2)
        return total / (E * (E - 1) / 2)

    def p_penalty_loss(self, gate_probs: torch.Tensor, indices: torch.Tensor, num_experts: int) -> torch.Tensor:
        """Load-balancing loss generalised for heterogeneous expert sizes (HMoE).

        Each expert's token-allocation fraction is weighted by its relative FFN
        size, so the penalty scales with actual compute consumed rather than
        token count alone.  When all experts are the same size the size weights
        are all 1 and this reduces exactly to calculate_load_balancing_loss.

        gate_probs : [N, E]  full softmax over all experts
        indices    : [N, K]  top-k expert indices
        """
        N, K = indices.shape
        P_hat = gate_probs.mean(dim=0)  # [E]

        expert_counts = torch.histc(
            indices.float(), bins=num_experts, min=0, max=num_experts - 1
        )
        T_i = expert_counts / (N * K)   # [E] token-allocation fraction

        ffn_dims = torch.tensor(
            self.expert_ffn_dims, dtype=gate_probs.dtype, device=gate_probs.device
        )
        # weight T_i by relative expert size so larger experts penalised more
        M_i = T_i * ffn_dims / ffn_dims.mean()

        return num_experts * torch.sum(M_i * P_hat)

    def calculate_load_balancing_loss(self, gate_probs, indices, num_experts):
        """
        gate_probs: [N, E] - The softmaxed output of the gating linear layer
        indices: [N, K] - The indices of the top-k experts chosen
        num_experts: The total number of experts (E)
        """
        N, K = indices.shape

        # 1. Calculate P_i: Mean probability allocated to each expert
        # We take the mean across the token dimension (N)
        P = gate_probs.mean(dim=0) # Shape: [E]

        # 2. Calculate f_i: Fraction of tokens that picked expert i in their Top-K
        # We create a binary mask of who was picked
        # (N, K) -> Count occurrences of each expert ID
        expert_counts = torch.histc(indices.float(), bins=num_experts, min=0, max=num_experts-1)
        f = expert_counts / (N * K) # Normalized frequency

        # 3. Calculate the auxiliary loss
        # Multiplying by E ensures the loss scale is independent of the number of experts
        loss_aux = num_experts * torch.sum(f * P)

        return loss_aux


