# FFN config group

Each option is a complete feed-forward block (its own `_target_`) mounted into a
transformer layer's `feed_forward` slot. Selecting an option swaps the whole block —
no `moe`/`glu` boolean flags, no code conditionals.

## Primitives
- `standard` — canonical FFN: `down(act(up(x)))` (`components.ffn.FFN`)
- `glu`      — SwiGLU FFN (`components.ffn.GLUFFN`)
- `moe`      — Mixture-of-Experts (`components.moe.MoEBlock`), 8 experts top-4, induced LOSN by default;
               transformer_moe's decoder. `expert_logic` selects the aggregator:
  - `standard` — linear convex sum of the top-k (softmax gate weights)
  - `losn`     — induced OWA: expert vectors ordered by output norm (`l2_rank`) or gate, shared rank weights
  - `elos`     — coordinate-wise ELOS: each feature sorted across experts, per-feature rank weights
  - `chimp`    — induced 2-additive Choquet over rank slots (Möbius form, monotone normalised measure)
  - `chimp_id` — 2-additive Choquet over named experts (dense only; see `dense_moe_chimp_id`)

  `gate_type` selects the router, independently of the aggregator:
  - `linear` (default) — crisp linear gate, topk + softmax
  - `fuzzy`  — Fuzzy C-Means membership router (`FuzzyRouter`, after Deng et al., IEEE TFS 2026):
    tokens → low-dim embedding, membership u_k ∝ ||e − p_k||^(−2/(m−1)) to learned (QR-orthonormal)
    prototypes. `fuzzy_mode: hybrid` logits = linear + α·log u (α learned, logged as
    `moe_fuzzy_alpha`; α → 0 is the crisp gate), `pure` logits = α·log u. Same topk/softmax/
    aggregation downstream, so `X_fuzzy` vs `X` isolates the gate (`dense_moe_std_fuzzy`,
    `sparse_2_8_std_fuzzy`; or `++model.decoder_layer.feed_forward.gate_type=fuzzy` on any MoE).

  Fuzzy aggregators need `gate_scale: true` (or a load-balancing loss for sparse routing) so the
  router receives a gradient; the model refuses a frozen router unless `allow_frozen_router: true`.

## How it's wired
`transformer_base` selects a default per layer in its defaults list:
```yaml
- ffn@encoder_layer.feed_forward: standard
- ffn@decoder_layer.feed_forward: standard
```
`transformer_moe` overrides the decoder: `- override ffn@decoder_layer.feed_forward: moe`.

Override from the CLI (replaces the whole block, cleanly):
```bash
python main.py model=transformer_moe model/ffn@model.decoder_layer.feed_forward=glu
python main.py model=transformer_base model/ffn@model.encoder_layer.feed_forward=moe
```

## MoE ablations

Two-table ablation isolating routing from raw capacity, and comparing aggregation
methods (standard / LOSN / Chimp-2Additive). Parameter arithmetic (d_model = D):

| Condition    | d_ffn/expert | E | k | Total FFN | Activated |
|--------------|-------------|---|---|-----------|-----------|
| dense        | 4D          | 1 | 1 | 8D²       | 8D²       |
| dense_wide   | 8D          | 1 | 1 | 16D²      | 16D²      | ← same total as sparse_2_8
| sparse_2_8   | 4D          | 8 | 2 | 64D²      | 16D²      | ← same activated as dense_wide
| sparse_4_8   | 2D          | 8 | 4 | 32D²      | 16D²      | ← total 4×dense, activated 2×
| dense_moe    | D/2         | 8 | 8 | 8D²       | 8D²       | ← params-matched to dense
| moe          | D           | 8 | 4 | 16D²      | 8D²       | ← activated-params matched to dense

**Table 1 — routing or capacity?** Compare dense vs dense_wide vs sparse_2_8 at one
aggregation. sparse_2_8 ≈ dense_wide ⇒ just capacity; sparse_2_8 > dense_wide ⇒ routing helps.

**Table 2 — which aggregation?** Fix the best capacity condition; compare
standard | losn | chimp, at d_model=256 and 512.

Run an ablation by overriding the decoder FFN:
```bash
python main.py model=transformer_moe \
  model/ffn@model.decoder_layer.feed_forward=sparse_2_8_losn d_model=256
```
