import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal

from .chimp import Batched_2Additive_Choquet

class EncoderFusion(nn.Module):
    """Fuse the stacked encoder layer outputs into one memory for cross-attention.

    Input [B, L_layers, L_src, D] → output [B, L_src, D]. At every token position the
    L layer vectors are aggregated; the operators mirror the decoder MoE aggregators
    (components.moe.MoEBlock) with layers in place of experts.

    method
    ------
    "standard"     : gate-weighted sum, sum_l p_l h_l (p = softmax of the layer gate).
    "simple_mean"  : uniform mean over layers.
    "losn"         : induced OWA / induced LOSN. Layers are ordered per token by their
                     L2 norm (the order-inducing variable) and combined with one rank-weight
                     vector w in R^L shared across features plus a scalar bias.
    "elos"         : coordinate-wise ELOS. Each feature is sorted independently across
                     layers and combined with per-feature rank weights W in R^{L x D}.
    "choquet"      : induced 2-additive Choquet integral; layers are placed in rank slots
                     by gate confidence (inputs gate-scaled so the gate learns).
    "choquet_norm" : induced 2-additive Choquet integral; rank slots by layer L2 norm.
    "choquet_id"   : 2-additive Choquet integral over named layers (no ordering), so the
                     interaction coefficients describe specific layer pairs.
    "lambda_fuzzy" / "lambda_fuzzy_norm" : Sugeno λ-measure variants (gate / norm order).
    "concat"       : no aggregation: the layers are concatenated along the sequence (plus a
                     learned layer embedding), so the decoder cross-attends over every layer.
                     Output [B, L_layers * L_src, D]; the upper bound for any fusion operator.

    source
    ------
    "states" : fuse the layer outputs h_l (default).
    "deltas" : fuse the per-layer residual-stream updates d_l = h_l - h_{l-1} and add the result
               to the last layer, memory = h_L + fuse(d_1..d_L). Requires include_embed (h_0);
               num_layers counts the stacked outputs, the operator sees num_layers - 1 deltas.
               The updates are far less correlated than the normalised outputs and their norms
               vary per token, so norm-induced orderings are not near-constant.

    All Choquet variants use components.chimp.Batched_2Additive_Choquet: Möbius form on
    per-feature values that are NOT sorted by value (so the min() pair terms are genuinely
    non-additive), a monotone measure by construction, normalised to mu(N) = 1, shared
    per group of choquet_group_size features.

    The layer gate is always computed (it feeds the "standard" weights, gate-ordered
    methods, the decoder MoE encoder signal and the test-time visualisations). Methods
    that order by the gate scale their inputs by L * p_l (gate_scale) so the gate
    receives a gradient; a gate-ordered method without it is rejected unless
    allow_frozen_gate=True.
    """
    GATE_ORDERED = ("choquet", "lambda_fuzzy")
    CHOQUET = ("choquet", "choquet_norm", "choquet_id")

    def __init__(self, d_model, num_layers, method="losn", gate_scale: bool = True,
                 allow_frozen_gate: bool = False, choquet_group_size: int = 64,
                 choquet_additive: bool = False, choquet_init: str = "random",
                 reg_l1: float = 0.01, source: str = "states"):
        super().__init__()
        if source not in ("states", "deltas"):
            raise ValueError(f"unknown encoder fusion source {source!r}")
        if source == "deltas" and method == "concat":
            raise ValueError("concat fuses nothing; use source='states'")
        self.source = source
        num_layers = num_layers - 1 if source == "deltas" else num_layers  # operator inputs
        self.num_layers = num_layers
        self.method = method
        self.gate_scale = gate_scale
        self.reg_l1 = reg_l1
        self.export_gate = False          # toggled True by SpectralAnalysisLogger at test time
        self.last_layer_weights = None    # [L_src, L_layers] cached gate probs (batch-mean)
        self.last_live_signal = None

        if method in self.GATE_ORDERED and not gate_scale and not allow_frozen_gate:
            raise ValueError(f"fusion method {method!r} orders layers by the gate; without "
                             "gate_scale the gate receives no gradient (frozen random order). "
                             "Set gate_scale=True or allow_frozen_gate=True (ablation only).")

        # gate: per-token layer importance from the layer-mean representation
        self.gate = nn.Linear(d_model, num_layers)

        if method == "losn":
            # uniform init: starts as the layer mean (rank weights carry no layer identity,
            # so a "later layers matter more" prior is not expressible here)
            self.losn_weights = nn.Parameter(torch.ones(num_layers) / num_layers)
            self.bias = nn.Parameter(torch.zeros(1))
        elif method == "elos":
            self.losn_weights = nn.Parameter(torch.ones(num_layers, d_model) / num_layers)
            self.bias = nn.Parameter(torch.zeros(d_model))
        elif method in self.CHOQUET:
            if d_model % choquet_group_size != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by choquet_group_size ({choquet_group_size})")
            self.aggregator = Batched_2Additive_Choquet(
                N_in=num_layers, num_groups=d_model // choquet_group_size,
                additive=choquet_additive, init=choquet_init,
            )
        elif method in ("lambda_fuzzy", "lambda_fuzzy_norm"):
            # singleton densities: constrained to [0,1] via sigmoid at forward time
            self.densities = nn.Parameter(torch.ones(num_layers) / num_layers)
            # lambda: unconstrained, solved implicitly but learned directly here
            # init at 0 (additive measure) for stability
            self.lambda_param = nn.Parameter(torch.zeros(1))
        elif method == "concat":
            self.layer_embed = nn.Parameter(torch.randn(num_layers, d_model) * 0.02)
        elif method not in ("standard", "simple_mean"):
            raise ValueError(f"unknown encoder fusion method {method!r}")

    def _choquet(self, x):
        """x: [B, L_src, L_layers, D] with layers in criterion order → [B, L_src, D]."""
        B, S, L, D = x.shape
        G = self.aggregator.G
        grouped = x.transpose(2, 3).reshape(B * S, G, D // G, L)   # [N, G, g, L]
        return self.aggregator(grouped).reshape(B, S, D)

    def compute_lambda_measure(self, densities):
        """
        Compute full FM from singleton densities using Sugeno λ-measure.
        densities: [num_layers] in (0, 1)
        returns: dict mapping frozenset -> value, or tensor of all 2^N values
        We compute only the values needed for the Choquet integral,
        i.e. the cumulative coalition values in sort order.
        """
        lam = self.lambda_param.squeeze()

        # for the Choquet integral we only need g(A_pi(j)) for each prefix
        # of the sorted input — we compute these on the fly in choquet_lambda
        return lam, densities
    
    def lambda_fuzzy(self, x, gate_probs=None):
        """
        Choquet integral with λ-fuzzy measure.
        x: [B, L_src, L_layers, D]
        gate_probs: [B, L_src, L_layers]
        returns: [B, L_src, D]
        """
        B, L_src, L_layers, D = x.shape

        # singleton densities constrained to (0, 1)
        densities = torch.sigmoid(self.densities)  # [num_layers]
        lam = self.lambda_param.squeeze()

        if gate_probs is not None: # sort by gate confidence
            rank_order = gate_probs.argsort(dim=-1, descending=True)  # [B, L_src, L_layers]
        else: # content-derived sort on L2 norm
            layer_norms = x.norm(dim=-1)
            rank_order = layer_norms.argsort(dim=-1, descending=True)
        sorted_x = x.gather(
            2, rank_order.unsqueeze(-1).expand(-1, -1, -1, D)
        )  # [B, L_src, L_layers, D]

        # gather densities in sort order: [B, L_src, L_layers]
        sorted_densities = densities[rank_order]  # [B, L_src, L_layers]

        # compute cumulative coalition measures g(A_pi(j)) via λ-measure recursion:
        # g(A ∪ {x}) = (1/λ)(g(A)(1 + λ·g({x})) + λ·g({x}) - g(A))
        #            = g(A) + g({x}) + λ·g(A)·g({x})    (simplified form)
        # with g(∅) = 0
        g = torch.zeros(B, L_src, device=x.device, dtype=x.dtype)
        measure_diffs = []
        for j in range(L_layers):
            d_j = sorted_densities[:, :, j]
            g_next = g + d_j + lam * g * d_j
            measure_diffs.append(g_next - g)
            g = g_next

        # Choquet integral: sum_j h_pi(j) * (g(A_pi(j)) - g(A_pi(j-1)))
        # coalition_measures[:,:,1:] - coalition_measures[:,:,:-1]: [B, L_src, L_layers]
        measure_diffs = torch.stack(measure_diffs, dim=2)  # [B, L_src, L_layers]

        # weighted sum over layers: [B, L_src, D]
        fused = torch.einsum("bsl,bsld->bsd", measure_diffs, sorted_x)

        return fused
    
    def regularization_loss(self):
        """reg_l1 * L1 of the normalised Choquet interaction coefficients (None if n/a)."""
        if self.method not in self.CHOQUET or self.aggregator.additive or self.reg_l1 <= 0:
            return None
        return self.reg_l1 * self.aggregator.regularization_loss()

    def forward(self, layer_outputs):
        """
        layer_outputs: [B, L_layers, L_src, D]
        returns: [B, L_src, D] ([B, L_layers * L_src, D] for concat)
        """
        if self.source == "deltas":
            if layer_outputs.size(1) != self.num_layers + 1:
                raise ValueError("source='deltas' needs the embedding in the layer stack (include_embed)")
            last = layer_outputs[:, -1]
            layer_outputs = layer_outputs.diff(dim=1)   # [B, L, L_src, D] residual-stream updates
        B, L_layers, L_src, D = layer_outputs.shape

        # rearrange to [B, L_src, L_layers, D] for token-level operations
        x = layer_outputs.transpose(1, 2)  # [B, L_src, L_layers, D]

        # gate on the per-token layer-mean representation
        mean_rep = x.mean(dim=2)                          # [B, L_src, D]
        gate_logits = self.gate(mean_rep)                 # [B, L_src, L_layers]
        gate_probs = F.softmax(gate_logits, dim=-1)       # [B, L_src, L_layers]

        # Live (non-detached) per-instance signal for conditioning decoder MoE gates.
        self.last_live_signal = gate_probs.mean(dim=1)    # [B, L_layers]
        if self.export_gate:
            # For norm-ordered / identity methods this gate does not drive fusion; the
            # cached value shows what it would attend to, for comparison only.
            self.last_layer_weights = gate_probs.detach().mean(0).cpu()  # [L_src, L_layers]

        # gate-ordered methods: scale by L * p (identity at uniform p) so the gate learns
        x_in = x * (gate_probs.unsqueeze(-1) * L_layers).to(x.dtype) \
            if (self.method in self.GATE_ORDERED and self.gate_scale) else x

        if self.method == "losn":
            # induced OWA: order layers by L2 norm, shared rank weights
            rank_order = x.norm(dim=-1).argsort(dim=-1, descending=True)   # [B, L_src, L_layers]
            sorted_x = x.gather(2, rank_order.unsqueeze(-1).expand(-1, -1, -1, D))
            fused = torch.einsum("bsld,l->bsd", sorted_x, self.losn_weights) + self.bias
        elif self.method == "elos":
            # coordinate-wise: every feature sorted independently across layers
            sorted_vals = x.sort(dim=2, descending=True).values
            fused = torch.einsum("bsld,ld->bsd", sorted_vals, self.losn_weights) + self.bias
        elif self.method == "choquet":
            rank_order = gate_probs.argsort(dim=-1, descending=True)
            fused = self._choquet(x_in.gather(2, rank_order.unsqueeze(-1).expand(-1, -1, -1, D)))
        elif self.method == "choquet_norm":
            rank_order = x.norm(dim=-1).argsort(dim=-1, descending=True)
            fused = self._choquet(x.gather(2, rank_order.unsqueeze(-1).expand(-1, -1, -1, D)))
        elif self.method == "choquet_id":
            fused = self._choquet(x)
        elif self.method == "lambda_fuzzy":
            fused = self.lambda_fuzzy(x_in, gate_probs)
        elif self.method == "lambda_fuzzy_norm":
            fused = self.lambda_fuzzy(x)
        elif self.method == "standard":
            fused = torch.einsum("bsld,bsl->bsd", x, gate_probs)
        elif self.method == "concat":
            return (layer_outputs + self.layer_embed[None, :, None]).flatten(1, 2)
        else:  # simple_mean
            fused = mean_rep

        return last + fused if self.source == "deltas" else fused


class CocaSpectrumPool(nn.Module):
    """Pooling over the patch (spatial) dimension for the CoCa spectrum CLS.

    Methods
    -------
    mean      — flat average over all patches; no learnable parameters.
    attention — single learnable query cross-attends to all patch tokens;
                learns which spectral positions to summarise.
    losn      — patches ranked by L2 norm (high-norm = strongest absorption),
                then aggregated with a learnable exponential rank-decay weight.
                Mirrors FuzzyEncoderFusion's LOSN over the spatial axis.
    choquet   — compress N patches to K representative groups via cross-attention,
                then apply a 2-additive Choquet integral over those K groups,
                capturing pairwise synergies between spectral regions.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        method: Literal["mean", "attention", "losn", "choquet"] = "mean",
        choquet_groups: int = 8,
        choquet_group_size: int = 64,
    ):
        super().__init__()
        self.method = method

        self.export_weights    = False   # toggled True by SpectralAnalysisLogger at test time
        self.last_patch_weights = None   # [N] effective weight per patch in spectral order
        self.last_group_attn   = None   # [K, N] group attention maps (choquet only)

        if method == "attention":
            self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
            self.pool_attn  = nn.MultiheadAttention(d_model, num_heads, batch_first=True)

        elif method == "losn":
            # Learnable decay rate; patches sorted by L2 norm so high-activation
            # spectral regions get more weight.  w[i] ∝ exp(-|decay| * i).
            self.rank_decay = nn.Parameter(torch.tensor(1.0))

        elif method == "choquet":
            K = choquet_groups
            self.K = K
            # Cross-attention compresses N patches → K spectral-region representatives
            self.group_queries       = nn.Parameter(torch.randn(1, K, d_model) * 0.02)
            self.group_attn          = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
            # 2-additive Choquet over the K named groups (criteria = group identity, no
            # ordering); same constrained Möbius-form aggregator as EncoderFusion / MoEBlock
            if d_model % choquet_group_size != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by choquet_group_size ({choquet_group_size})")
            self.aggregator          = Batched_2Additive_Choquet(N_in=K, num_groups=d_model // choquet_group_size)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        """
        memory : [B, N_patches, d_model]
        returns: [B, d_model]
        """
        B, N, D = memory.shape
        self.last_patch_weights = None
        self.last_group_attn    = None

        if self.method == "mean":
            if self.export_weights:
                self.last_patch_weights = torch.full((N,), 1.0 / N)
            return memory.mean(dim=1)

        elif self.method == "attention":
            q = self.pool_query.expand(B, -1, -1)
            out, attn_w = self.pool_attn(
                q, memory, memory,
                need_weights=self.export_weights,
                average_attn_weights=True,
            )
            if self.export_weights and attn_w is not None:
                # attn_w: [B, 1, N] → average over batch → [N]
                self.last_patch_weights = attn_w.squeeze(1).detach().mean(0).cpu()
            return out.squeeze(1)

        elif self.method == "losn":
            norms      = memory.norm(dim=-1)                    # [B, N]
            rank_order = norms.argsort(dim=-1, descending=True) # [B, N]
            sorted_mem = memory.gather(
                1, rank_order.unsqueeze(-1).expand(-1, -1, D)
            )                                                    # [B, N, D]
            ranks   = torch.arange(N, device=memory.device, dtype=memory.dtype)
            weights = torch.exp(-self.rank_decay.abs() * ranks)
            weights = weights / weights.sum()                   # [N] in rank order
            if self.export_weights:
                # Un-sort: map rank weights back to original spectral patch positions
                patch_w = torch.zeros(B, N, device=memory.device, dtype=weights.dtype)
                patch_w.scatter_(1, rank_order, weights[None].expand(B, -1))
                self.last_patch_weights = patch_w.detach().mean(0).cpu()  # [N]
            return (sorted_mem * weights[None, :, None]).sum(dim=1)  # [B, D]

        elif self.method == "choquet":
            # Compress patches → K group representatives
            gq = self.group_queries.expand(B, -1, -1)          # [B, K, D]
            groups, grp_attn_w = self.group_attn(
                gq, memory, memory,
                need_weights=self.export_weights,
                average_attn_weights=True,
            )
            if self.export_weights and grp_attn_w is not None:
                # grp_attn_w: [B, K, N] → average over batch
                self.last_group_attn    = grp_attn_w.detach().mean(0).cpu()  # [K, N]
                self.last_patch_weights = grp_attn_w.detach().mean(0).mean(0).cpu()  # [N]

            # 2-additive Choquet integral over the K groups, per feature
            G = self.aggregator.G
            grouped = groups.transpose(1, 2).reshape(B, G, D // G, self.K)  # [B, G, g, K]
            out = self.aggregator(grouped).reshape(B, D)
            return out                                           # [B, D]

        raise ValueError(f"Unknown CocaSpectrumPool method: {self.method!r}")

class EvidenceChoquet(nn.Module):
    """2-additive Choquet integral over spectral-band evidence, appended to the memory as tokens.

    The Choquet criteria are K contiguous wavenumber bands (fixed identities, so m_kl is a
    band x band interaction) and the values are bounded detector scores, not hidden coordinates:
    for each of F learned concepts, a band-specific detector scores every patch in the band and
    the strongest response, through a sigmoid, is s[b, k, f] in [0, 1] ("pattern f is present in
    band k"). One monotone measure per concept aggregates the K band scores into c[b, f] in [0, 1];
    min(s_k, s_l) is then a genuine conjunction (positive m_kl: the bands are complementary
    evidence, negative: redundant). The F concept scores are projected to num_tokens extra memory
    tokens the decoder cross-attends to, next to the patches.

    additive=True drops the pair terms (a per-concept weighted mean over bands): the control that
    isolates non-additivity, with everything else identical.

    Input [B, P, D] patch memory -> output [B, num_tokens, D].
    """

    def __init__(self, d_model: int, num_bands: int = 8, num_concepts: int = 64, num_tokens: int = 4,
                 additive: bool = False, init: str = "random"):
        super().__init__()
        self.K, self.F, self.T, self.D = num_bands, num_concepts, num_tokens, d_model
        # band-specific detectors: [K, D, F] (+ bias), so a concept can look for different patterns per band
        self.det_w = nn.Parameter(torch.randn(num_bands, d_model, num_concepts) / d_model ** 0.5)
        self.det_b = nn.Parameter(torch.zeros(num_bands, num_concepts))
        # one measure per concept: G = F groups of width 1 over K criteria
        self.aggregator = Batched_2Additive_Choquet(N_in=num_bands, num_groups=num_concepts,
                                                    additive=additive, init=init)
        self.out = nn.Linear(num_concepts, num_tokens * d_model)
        self.norm = nn.LayerNorm(d_model)
        self.last_scores = None  # [B, K, F] band scores, [B, F] concept scores (test-time inspection)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        B, P, D = patches.shape
        bands = torch.tensor_split(patches, self.K, dim=1)               # K x [B, P_k, D]
        # strongest detector response per band (max over the band's patches)
        s = torch.stack([torch.einsum("bpd,df->bpf", h, self.det_w[k]).amax(dim=1)
                         for k, h in enumerate(bands)], dim=1)           # [B, K, F]
        s = torch.sigmoid(s + self.det_b)                                # bounded evidence in [0, 1]
        c = self.aggregator(s.transpose(1, 2).unsqueeze(2)).squeeze(2)   # [N=B, G=F, 1, K] -> [B, F]
        self.last_scores = (s.detach(), c.detach())
        self.live_concepts = c                                           # [B, F] (evidence_fg_weight loss)
        tokens = self.out(c.to(self.out.weight.dtype)).view(B, self.T, D)
        return self.norm(tokens)
