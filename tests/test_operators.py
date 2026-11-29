"""Deterministic tests for the fuzzy aggregation operators.

Covers the MoE decoder aggregators (standard / losn / elos / chimp / chimp_id), the
2-additive Choquet module, encoder layer fusion and the CoCa Choquet pool: branch
taken, number of active experts, gradients on the router and aggregation parameters,
and the mathematical properties the manuscript relies on.
"""
from unittest import mock

import pytest
import torch

from matformer.models.components.chimp import Batched_2Additive_Choquet
from matformer.models.components.fusion import CocaSpectrumPool, EncoderFusion
from matformer.models.components.moe import MoEBlock

D, E, F_DIM, GS = 32, 4, 16, 8   # d_model, experts, expert width, Choquet group size


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def make_moe(logic, top_k, **kw):
    kw.setdefault("homogeneous", True)
    return MoEBlock(D, F_DIM, E, top_k, expert_logic=logic, chimp_group_size=GS, **kw)


def run(block, n_tokens=24):
    x = torch.randn(2, n_tokens // 2, D)
    return block(x), x


def dense_expert_outputs(block, x):
    flat = x.reshape(-1, D)
    return block._run_experts_batched(flat, flat.dtype)          # [N, E, D]


def experts_permuted(block, perm):
    """Copy of `block` with its experts relabelled (expert perm[i] moved to slot i)."""
    clone = make_moe(block.expert_logic, block.top_k, l2_rank=block.l2_rank,
                     gate_scale=block.gate_scale, allow_frozen_router=True)
    clone.load_state_dict(block.state_dict())
    with torch.no_grad():
        for name in ("gW1", "gb1", "gW2", "gb2"):
            getattr(clone, name).copy_(getattr(block, name)[perm])
        clone.gate.weight.copy_(block.gate.weight[perm])
        clone.gate.bias.copy_(block.gate.bias[perm])
    return clone


# ---------------------------------------------------------------------------
# MoE: branch, active experts, gradients
# ---------------------------------------------------------------------------

PASSES = {"standard": "standard_pass", "losn": "losn_pass", "elos": "losn_pass",
          "chimp": "chimp_pass", "chimp_id": "chimp_pass"}
CASES = [(logic, k) for logic in ("standard", "losn", "elos", "chimp") for k in (2, E)] + [("chimp_id", E)]


@pytest.mark.parametrize("logic,top_k", CASES)
def test_moe_branch_and_active_experts(logic, top_k):
    block = make_moe(logic, top_k).eval()
    with mock.patch.object(MoEBlock, PASSES[logic], autospec=True,
                           side_effect=getattr(MoEBlock, PASSES[logic])) as spy:
        out, x = run(block)
    assert spy.call_count == 1
    assert out.shape == x.shape
    # experts computed (and aggregated) per token = top_k
    assert block.last_expert_outputs.shape == (x.numel() // D, top_k, D)
    if logic in ("chimp", "chimp_id"):
        assert block.batched_aggregator.K == top_k


@pytest.mark.parametrize("logic,top_k", CASES)
def test_moe_default_router_and_aggregator_receive_gradient(logic, top_k):
    block = make_moe(logic, top_k).train()           # defaults: gate_scale=True
    out, _ = run(block)
    out.pow(2).mean().backward()
    assert block.gate.weight.grad is not None and block.gate.weight.grad.abs().sum() > 0
    assert block.gW1.grad.abs().sum() > 0 and block.gW2.grad.abs().sum() > 0
    if logic in ("losn", "elos"):
        assert block.losn_weights.grad.abs().sum() > 0
    if logic in ("chimp", "chimp_id"):
        agg = block.batched_aggregator
        assert agg.raw_v.grad.abs().sum() > 0 and agg.raw_w.grad.abs().sum() > 0


@pytest.mark.parametrize("logic", ["losn", "elos", "chimp"])
def test_frozen_router_is_detected(logic):
    """Sparse fuzzy routing without gate_scale: the gate selects experts but gets no gradient."""
    block = make_moe(logic, 2, gate_scale=False, allow_frozen_router=True).train()
    assert block.gate_controls_output()
    assert not block.router_receives_gradient(aux_loss_applied=False)
    assert block.router_receives_gradient(aux_loss_applied=True)   # load balancing trains it
    out, _ = run(block)
    out.pow(2).mean().backward()
    assert block.gate.weight.grad is None or block.gate.weight.grad.abs().sum() == 0


def test_router_flags_for_defaults():
    for logic, k in CASES:
        assert make_moe(logic, k).router_receives_gradient(aux_loss_applied=False)


def test_chimp_id_requires_dense_routing():
    with pytest.raises(ValueError):
        make_moe("chimp_id", 2)


# ---------------------------------------------------------------------------
# Operator definitions
# ---------------------------------------------------------------------------

def test_losn_is_induced_owa_over_whole_vectors():
    block = make_moe("losn", E, l2_rank=True, gate_scale=False).eval()
    with torch.no_grad():
        block.losn_weights.copy_(torch.randn(E))
        block.bias.fill_(0.3)
    out, x = run(block)
    v = dense_expert_outputs(block, x)
    order = v.norm(dim=-1).argsort(dim=-1, descending=True)
    ranked = v.gather(1, order.unsqueeze(-1).expand(-1, -1, D))
    expected = torch.einsum("nkd,k->nd", ranked, block.losn_weights) + 0.3
    torch.testing.assert_close(out.reshape(-1, D), expected, rtol=1e-5, atol=1e-5)
    # rank weights carry no expert identity: relabelling the experts changes nothing
    perm = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(experts_permuted(block, perm).eval()(x), out, rtol=1e-5, atol=1e-5)


def test_elos_is_coordinatewise_order_statistic():
    block = make_moe("elos", E, gate_scale=False).eval()
    with torch.no_grad():
        block.losn_weights.copy_(torch.randn(E, D))
    out, x = run(block)
    v = dense_expert_outputs(block, x)
    expected = torch.einsum("nkd,kd->nd", v.sort(dim=1, descending=True).values, block.losn_weights)
    torch.testing.assert_close(out.reshape(-1, D), expected, rtol=1e-5, atol=1e-5)
    # W[:, d] = (1, 0, ..., 0) is the per-feature max over experts
    with torch.no_grad():
        block.losn_weights.zero_()
        block.losn_weights[0] = 1.0
    torch.testing.assert_close(block(x).reshape(-1, D), v.max(dim=1).values, rtol=1e-5, atol=1e-5)


def test_chimp_slots_vs_chimp_id_criteria():
    """chimp attaches the measure to induced rank slots (expert labels irrelevant);
    chimp_id attaches it to named experts (relabelling changes the output)."""
    perm = torch.tensor([2, 0, 3, 1])
    slots = make_moe("chimp", E, l2_rank=True, gate_scale=False).eval()
    out, x = run(slots)
    torch.testing.assert_close(experts_permuted(slots, perm).eval()(x), out, rtol=1e-5, atol=1e-5)

    named = make_moe("chimp_id", E, gate_scale=False).eval()
    out_id = named(x)
    assert not torch.allclose(experts_permuted(named, perm).eval()(x), out_id, atol=1e-4)


# ---------------------------------------------------------------------------
# 2-additive Choquet module
# ---------------------------------------------------------------------------

def _owa_fit_residual(agg, h):
    """Relative residual of the best per-group OWA (linear in per-feature sorted inputs)."""
    y = agg(h)                                                 # [N, G, g]
    hs = h.sort(dim=-1, descending=True).values                # [N, G, g, K]
    res = []
    for g in range(agg.G):
        A = hs[:, g].reshape(-1, agg.K)
        b = y[:, g].reshape(-1, 1)
        coef = torch.linalg.lstsq(A, b).solution
        res.append(((A @ coef - b).norm() / b.norm()).item())
    return max(res)


def test_choquet_interaction_is_non_additive():
    agg = Batched_2Additive_Choquet(N_in=4, num_groups=3)
    with torch.no_grad():                                       # make interactions sizeable
        agg.raw_w.mul_(3.0)
    h = torch.randn(512, 3, 5, 4)
    assert _owa_fit_residual(agg, h) > 0.05                     # not an OWA in disguise

    # the manuscript's original form (Möbius terms on value-sorted inputs) collapses to an OWA
    sorted_h = h.sort(dim=-1, descending=True).values
    collapsed = Batched_2Additive_Choquet(N_in=4, num_groups=3)
    collapsed.load_state_dict(agg.state_dict())
    y_sorted = collapsed(sorted_h)
    for g in range(3):
        A = sorted_h[:, g].reshape(-1, 4)
        b = y_sorted[:, g].reshape(-1, 1)
        coef = torch.linalg.lstsq(A, b).solution
        assert (A @ coef - b).norm() / b.norm() < 1e-4


def test_choquet_matches_explicit_mobius_form():
    agg = Batched_2Additive_Choquet(N_in=3, num_groups=1)
    h = torch.randn(7, 1, 2, 3)
    v, w = agg.get_mobius_capacities()
    pairs = [(0, 1), (0, 2), (1, 2)]
    expected = sum(v[0, k] * h[..., k] for k in range(3)) + \
        sum(w[0, p] * torch.minimum(h[..., i], h[..., j]) for p, (i, j) in enumerate(pairs))
    torch.testing.assert_close(agg(h), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("init", ["random", "additive"])
def test_choquet_measure_is_monotone_and_normalised(init):
    agg = Batched_2Additive_Choquet(N_in=5, num_groups=4, init=init)
    if init == "random":
        with torch.no_grad():                                   # strongly negative pairs
            agg.raw_w.mul_(5.0).sub_(2.0)
    mu = agg.measure()                                          # [G, 2^K]
    torch.testing.assert_close(mu[:, 0], torch.zeros(4), atol=1e-6, rtol=0)
    torch.testing.assert_close(mu[:, -1], torch.ones(4), atol=1e-5, rtol=0)
    for A in range(2 ** 5):
        for k in range(5):
            if not A >> k & 1:
                assert (mu[:, A | (1 << k)] >= mu[:, A] - 1e-6).all()


def test_choquet_real_valued_inputs_are_shift_equivariant():
    """Asymmetric Choquet integral: C(h + c) = C(h) + c * mu(N), mu(N) = 1."""
    agg = Batched_2Additive_Choquet(N_in=4, num_groups=2)
    h = torch.randn(10, 2, 3, 4)
    torch.testing.assert_close(agg(h - 2.5), agg(h) - 2.5, rtol=1e-5, atol=1e-5)


def test_choquet_additive_control_and_init():
    additive = Batched_2Additive_Choquet(N_in=4, num_groups=2, additive=True)
    assert additive.raw_w is None
    h = torch.randn(6, 2, 3, 4)
    v, w = additive.get_mobius_capacities()
    assert torch.count_nonzero(w) == 0
    torch.testing.assert_close(additive(h), torch.einsum("ngwk,gk->ngw", h, v))

    flat = Batched_2Additive_Choquet(N_in=4, num_groups=2, init="additive")
    torch.testing.assert_close(flat(h), h.mean(-1), rtol=1e-5, atol=1e-6)  # uniform mean at init
    assert flat.regularization_loss() == 0


# ---------------------------------------------------------------------------
# Encoder layer fusion
# ---------------------------------------------------------------------------

FUSION_METHODS = ["standard", "simple_mean", "losn", "elos", "choquet", "choquet_norm",
                  "choquet_id", "lambda_fuzzy", "lambda_fuzzy_norm"]
L_LAYERS = 3


def make_fusion(method, **kw):
    return EncoderFusion(D, L_LAYERS, method=method, choquet_group_size=GS, **kw)


@pytest.mark.parametrize("method", FUSION_METHODS)
def test_fusion_shapes_and_gradients(method):
    fusion = make_fusion(method)
    layers = torch.randn(2, L_LAYERS, 5, D, requires_grad=True)
    out = fusion(layers)
    assert out.shape == (2, 5, D)
    out.pow(2).mean().backward()
    assert layers.grad.abs().sum() > 0
    if method in ("standard", "choquet", "lambda_fuzzy"):     # the gate drives these
        assert fusion.gate.weight.grad.abs().sum() > 0
    if method in EncoderFusion.CHOQUET:
        assert fusion.aggregator.raw_w.grad.abs().sum() > 0
        assert fusion.regularization_loss() is not None


def test_fusion_frozen_gate_is_rejected():
    with pytest.raises(ValueError):
        make_fusion("choquet", gate_scale=False)
    make_fusion("choquet", gate_scale=False, allow_frozen_gate=True)


def test_fusion_losn_and_elos_definitions():
    layers = torch.randn(2, L_LAYERS, 5, D)
    x = layers.transpose(1, 2)                                 # [B, S, L, D]

    losn = make_fusion("losn")
    torch.testing.assert_close(losn(layers), x.mean(dim=2))   # uniform init = layer mean
    with torch.no_grad():
        losn.losn_weights.copy_(torch.tensor([0.7, 0.2, 0.1]))
    order = x.norm(dim=-1).argsort(dim=-1, descending=True)
    ranked = x.gather(2, order.unsqueeze(-1).expand(-1, -1, -1, D))
    torch.testing.assert_close(losn(layers), torch.einsum("bsld,l->bsd", ranked, losn.losn_weights))

    elos = make_fusion("elos")
    with torch.no_grad():
        elos.losn_weights.zero_()
        elos.losn_weights[0] = 1.0
    torch.testing.assert_close(elos(layers), x.max(dim=2).values)  # per-feature max over layers


def test_fusion_deltas_and_concat():
    layers = torch.randn(2, L_LAYERS + 1, 5, D)               # embedding + L layers
    deltas = EncoderFusion(D, L_LAYERS + 1, method="losn", source="deltas")
    assert deltas.num_layers == L_LAYERS
    with torch.no_grad():
        deltas.losn_weights.zero_()
    torch.testing.assert_close(deltas(layers), layers[:, -1])  # zero weights: last layer only
    with torch.no_grad():
        deltas.losn_weights.fill_(-1.0)
    torch.testing.assert_close(deltas(layers), layers[:, 0])   # updates telescope back to h_0
    with pytest.raises(ValueError):
        deltas(layers[:, 1:])                                  # embedding missing

    concat = make_fusion("concat")
    out = concat(layers[:, 1:])
    assert out.shape == (2, L_LAYERS * 5, D)
    torch.testing.assert_close(out[:, 5:10], layers[:, 2] + concat.layer_embed[1])


def test_moe_expert_widths_and_styles():
    widths = [64, 96, 128, 160]                                # above the min_ffn clamp for d_model 128
    moe = MoEBlock(128, 64, 4, 4, expert_logic="losn", homogeneous=True,
                   expert_widths=widths, styles=["standard", "tanh"])
    assert moe.experts is not None and moe.expert_ffn_dims == widths
    assert [e.style for e in moe.experts[:2]] == ["standard", "tanh"]
    assert make_moe("losn", E, styles=["silu"]).experts is not None   # non-ReLU: no grouped path
    assert make_moe("losn", E).experts is None


def test_coca_pool_choquet():
    pool = CocaSpectrumPool(D, num_heads=4, method="choquet", choquet_groups=4, choquet_group_size=GS)
    memory = torch.randn(3, 9, D, requires_grad=True)
    out = pool(memory)
    assert out.shape == (3, D)
    out.pow(2).mean().backward()
    assert pool.aggregator.raw_w.grad.abs().sum() > 0
    assert pool.group_queries.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Fuzzy (FCM membership) router
# ---------------------------------------------------------------------------

def test_fuzzy_membership_is_fcm():
    """log_membership matches the textbook FCM formula and each row sums to 1."""
    block = make_moe("standard", E, gate_type="fuzzy", fuzzy_dim=8, fuzzy_m=2.5)
    router = block.fuzzy_gate
    x = torch.randn(10, D)
    u = router.log_membership(x).exp()
    d = torch.cdist(router.embed(x), router.expert_prototypes())
    q = 2.0 / (2.5 - 1.0)
    ref = 1.0 / ((d.unsqueeze(-1) / d.unsqueeze(1)) ** q).sum(-1)
    torch.testing.assert_close(u, ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(u.sum(-1), torch.ones(10))
    Q = router.expert_prototypes().detach() / router.proto_scale.detach().unsqueeze(-1)
    torch.testing.assert_close(Q @ Q.T, torch.eye(E), atol=1e-5, rtol=0)  # orthonormal


def test_fuzzy_hybrid_nests_crisp_gate():
    """With alpha -> 0 and the same linear weights, the hybrid fuzzy MoE equals the crisp one."""
    for k in (2, E):
        crisp = make_moe("standard", k).eval()
        fuzzy = make_moe("standard", k, gate_type="fuzzy", fuzzy_alpha_init=1e-12).eval()
        sd = {n: v for n, v in crisp.state_dict().items() if not n.startswith("gate.")}
        fuzzy.load_state_dict(sd, strict=False)
        with torch.no_grad():
            fuzzy.fuzzy_gate.linear.weight.copy_(crisp.gate.weight)
            fuzzy.fuzzy_gate.linear.bias.copy_(crisp.gate.bias)
        x = torch.randn(2, 12, D)
        torch.testing.assert_close(fuzzy(x), crisp(x))


@pytest.mark.parametrize("mode", ["hybrid", "pure"])
@pytest.mark.parametrize("logic,top_k", [("standard", 2), ("standard", E), ("losn", 2)])
def test_fuzzy_router_receives_gradient(mode, logic, top_k):
    block = make_moe(logic, top_k, gate_type="fuzzy", fuzzy_mode=mode, fuzzy_dim=8).train()
    assert block.gate is None
    assert block.router_receives_gradient(aux_loss_applied=False)
    out, x = run(block)
    assert out.shape == x.shape
    out.pow(2).mean().backward()
    r = block.fuzzy_gate
    for p in (r.embed.weight, r.prototypes, r.proto_scale, r.log_alpha):
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert (r.linear is not None) == (mode == "hybrid")
    if r.linear is not None:
        assert r.linear.weight.grad.abs().sum() > 0


def test_fuzzy_router_validation():
    with pytest.raises(ValueError):
        make_moe("standard", E, gate_type="fuzzy", fuzzy_dim=E - 1)   # orthogonal needs dim >= E
    with pytest.raises(ValueError):
        make_moe("standard", E, gate_type="fuzzy", fuzzy_m=1.0)
    with pytest.raises(ValueError):
        make_moe("standard", E, gate_type="bogus")
