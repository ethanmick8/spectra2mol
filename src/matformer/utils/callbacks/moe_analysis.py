"""
MoE Test Analyzer callback.

Captures expert routing and outputs from the teacher-forced decode pass
already run in predict_step (the same pass that populates attn_weights),
then produces five analyses:

  1. Expert × FG attribution heatmap  — which experts fire for which
     functional groups (per decoder layer, logged as image + W&B Table).
  2. UMAP of expert output embeddings — two panels: colored by expert_id
     and by functional-group label (one designated decoder layer).
  3. Routing entropy + Gini per layer — scalar metrics + bar-chart figure
     comparing balance across all encoder and decoder MoE layers.
  4. Expert output pairwise cosine similarity per layer — reveals whether
     experts produce geometrically distinct or redundant representations.
  5. Learned aggregation parameter visualization:
       - LOSN  : rank-weight bar chart per layer.
       - Chimp : singleton importance + pairwise interaction heatmap.
       - Standard / OWA: empirical rank-slot utilization from routing data.
"""

import gc
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from pytorch_lightning.loggers import WandbLogger

from .base import BaseSmilesLogger
from matformer.models.components.moe import MoEBlock
import matformer.utils.plotting as plotting
from matformer.utils.plotting import _rdkit_fg_positions, _FG_SMARTS
from matformer.utils.smiles_tokens import (
    classify_smiles_positions,
    SMILES_TOKEN_CATEGORIES,
    _CAT_TO_IDX,
)

_FG_NAMES: List[str] = list(_FG_SMARTS.keys())
_FG_NAME_TO_IDX: Dict[str, int] = {n: i for i, n in enumerate(_FG_NAMES)}


class MoETestAnalyzer(BaseSmilesLogger):
    """
    Test-time MoE expert behavior analysis callback.

    Parameters
    ----------
    max_umap_tokens : int
        Max number of tokens (positions) to store expert outputs for UMAP.
        Each token costs K * D floats; default 4000 tokens is ~80 MB for
        K=8, D=512 in float32.
    umap_layer_idx : int
        Which decoder MoE layer (0-indexed, negative indexing OK) to use
        for the UMAP plot.  -1 = last decoder layer.
    token_offset : int
        Offset from SMILES character position to decoder token position.
        0 works when the generated sequence starts directly with SMILES
        characters (consistent with how attn_weights are indexed).
    """

    def __init__(
        self,
        max_umap_tokens: int = 4000,
        umap_layer_idx: int = -1,
        token_offset: int = 0,
    ):
        super().__init__()
        self.max_umap_tokens = max_umap_tokens
        self.umap_layer_idx = umap_layer_idx
        self.token_offset = token_offset
        self._reset()

    # -----------------------------------------------------------------------
    # State management
    # -----------------------------------------------------------------------

    def _reset(self):
        # {layer_name: list of [B, L, K] routing-index tensors}
        self._layer_indices: Dict[str, List[torch.Tensor]] = defaultdict(list)
        # {layer_name: {"sum": [K,K] Tensor, "count": int}} — running cosine sim
        self._sim_accum: Dict[str, Dict] = {}
        # Designated UMAP layer (resolved from umap_layer_idx on first batch)
        self._umap_layer: Optional[str] = None
        # Accumulated expert outputs for the UMAP layer
        self._umap_outputs: List[torch.Tensor] = []   # each [n, K, D]
        self._umap_idx: List[torch.Tensor] = []       # each [n, K] — expert IDs
        self._umap_labels: List[Tuple[int, int]] = [] # (sample_idx, tok_pos)
        self._umap_tokens: int = 0
        # Decoded SMILES (top-1 beam) per sample
        self._smiles: List[str] = []
        self._n_samples: int = 0
        # Layer metadata (populated on first batch)
        self._layer_meta: Dict[str, dict] = {}

    # -----------------------------------------------------------------------
    # Data collection
    # -----------------------------------------------------------------------

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        preds = outputs["preds"]          # [B, K_beams, S]
        B = preds.size(0)

        # Decode top-1 predictions
        top1_ids = preds[:, 0, :]         # [B, S]
        decoded = pl_module.tokenizer.batch_decode(top1_ids, skip_special_tokens=True)
        batch_smiles = [s.replace(' ', '') for s in decoded]
        sample_start = self._n_samples
        self._smiles.extend(batch_smiles)
        self._n_samples += B

        # Resolve the UMAP layer once (requires iterating modules)
        if self._umap_layer is None:
            dec_names = sorted(
                name for name, mod in pl_module.named_modules()
                if isinstance(mod, MoEBlock) and 'decoder' in name
                   and mod.last_indices is not None
            )
            if dec_names:
                self._umap_layer = dec_names[self.umap_layer_idx % len(dec_names)]

        for name, module in pl_module.named_modules():
            if not isinstance(module, MoEBlock) or module.last_indices is None:
                continue

            is_decoder = 'decoder' in name
            K = module.top_k
            E = module.num_experts

            # --- Routing indices: [B*L, K] → [B, L, K] ---
            idx_flat = module.last_indices.cpu()   # [N, K]
            N = idx_flat.size(0)
            actual_L = N // B if B > 0 else N
            idx_3d = idx_flat.view(B, actual_L, K)
            self._layer_indices[name].append(idx_3d)

            # --- Running cosine similarity (all layers, no extra storage) ---
            if module.last_expert_outputs is not None:
                out = module.last_expert_outputs.cpu().float()  # [N, K, D]
                normed = F.normalize(out, dim=-1)
                gram = torch.bmm(normed, normed.transpose(1, 2)).mean(dim=0)  # [K, K]
                if name not in self._sim_accum:
                    self._sim_accum[name] = {"sum": gram.clone(), "count": 1}
                else:
                    c = self._sim_accum[name]["count"]
                    self._sim_accum[name]["sum"] = (
                        self._sim_accum[name]["sum"] * c + gram
                    ) / (c + 1)
                    self._sim_accum[name]["count"] += 1

            # --- Expert outputs for UMAP (designated layer only) ---
            if (name == self._umap_layer
                    and module.last_expert_outputs is not None
                    and self._umap_tokens < self.max_umap_tokens):
                out = module.last_expert_outputs.cpu().float()  # [N, K, D]
                remaining = self.max_umap_tokens - self._umap_tokens
                n_take = min(N, remaining)
                self._umap_outputs.append(out[:n_take])
                self._umap_idx.append(idx_flat[:n_take])
                for flat_i in range(n_take):
                    b_i = flat_i // actual_L
                    pos_i = flat_i % actual_L
                    self._umap_labels.append((sample_start + b_i, pos_i))
                self._umap_tokens += n_take

            # --- Layer metadata (first batch only) ---
            if name not in self._layer_meta:
                self._layer_meta[name] = {
                    "is_decoder": is_decoder,
                    "num_experts": E,
                    "top_k": K,
                    "expert_logic": module.expert_logic,
                    "module": module,   # reference for parameter inspection in epoch_end
                }

    # -----------------------------------------------------------------------
    # Analysis + logging
    # -----------------------------------------------------------------------

    def on_test_epoch_end(self, trainer, pl_module):
        if not self._layer_meta:
            self._reset()
            return
        if not isinstance(trainer.logger, WandbLogger):
            print("[MoETestAnalyzer] Non-WandbLogger detected; skipping MoE plots.")
            self._reset()
            return

        enc_layers = sorted(n for n, m in self._layer_meta.items() if not m["is_decoder"])
        dec_layers = sorted(n for n, m in self._layer_meta.items() if m["is_decoder"])
        all_layers = enc_layers + dec_layers

        # ---- 1a. Expert × FG Attribution (decoder only) ----
        for name in dec_layers:
            fig, table = self._build_fg_attribution(name)
            short = _short(name)
            if fig is not None:
                trainer.logger.experiment.log(
                    {f"moe_analysis/fg_attribution/{short}": wandb.Image(fig)}
                )
                plt.close(fig)
            if table is not None:
                trainer.logger.experiment.log(
                    {f"moe_analysis/fg_attribution_table/{short}": table}
                )

        # ---- 1b. Expert × Token-Type Attribution (rank-0, decoder only) ----
        for name in dec_layers:
            fig = self._build_token_attribution(name)
            short = _short(name)
            if fig is not None:
                trainer.logger.experiment.log(
                    {f"moe_analysis/token_attribution/{short}": wandb.Image(fig)}
                )
                plt.close(fig)

        # ---- 2. UMAP ----
        if self._umap_layer and self._umap_outputs:
            fig = self._build_umap()
            if fig is not None:
                short = _short(self._umap_layer)
                trainer.logger.experiment.log(
                    {f"moe_analysis/expert_umap/{short}": wandb.Image(fig)}
                )
                plt.close(fig)

        # ---- 3. Routing entropy / Gini (scalars + figure) ----
        entropy_vals, gini_vals = {}, {}
        for name in all_layers:
            ent, gini = self._compute_entropy_gini(name)
            entropy_vals[name] = ent
            gini_vals[name] = gini
            short = _short(name)
            pl_module.log(f"moe_test/entropy/{short}", ent)
            pl_module.log(f"moe_test/gini/{short}", gini)

        fig = plotting.create_routing_entropy_figure(entropy_vals, gini_vals, self._layer_meta)
        if fig is not None:
            trainer.logger.experiment.log({"moe_analysis/routing_entropy": wandb.Image(fig)})
            plt.close(fig)

        # ---- 4. Expert cosine similarity (all layers with stored outputs) ----
        for name in all_layers:
            if name not in self._sim_accum:
                continue
            mean_gram = self._sim_accum[name]["sum"].numpy()
            E = self._layer_meta[name]["num_experts"]
            fig = plotting.create_expert_similarity_figure(mean_gram, _short(name), E)
            if fig is not None:
                short = _short(name)
                trainer.logger.experiment.log(
                    {f"moe_analysis/expert_sim/{short}": wandb.Image(fig)}
                )
                plt.close(fig)

        # ---- 5. Aggregation parameter plots ----
        for name in all_layers:
            module = self._layer_meta[name]["module"]
            logic  = self._layer_meta[name]["expert_logic"]
            K      = self._layer_meta[name]["top_k"]
            short  = _short(name)

            if logic == "losn" and hasattr(module, 'losn_weights'):
                weights = module.losn_weights.detach().cpu().float().numpy()
                fig = plotting.create_losn_weights_figure(weights, short)
                if fig is not None:
                    trainer.logger.experiment.log(
                        {f"moe_analysis/losn_weights/{short}": wandb.Image(fig)}
                    )
                    plt.close(fig)

            elif logic in ("chimp", "chimp_id") and hasattr(module, 'batched_aggregator'):
                with torch.no_grad():
                    v, w_pairs = module.batched_aggregator.get_mobius_capacities()
                i_idx = module.batched_aggregator.i_idx.cpu().numpy()
                j_idx = module.batched_aggregator.j_idx.cpu().numpy()
                fig = plotting.create_chimp_capacities_figure(
                    v.cpu().float().numpy(),
                    w_pairs.cpu().float().numpy(),
                    i_idx, j_idx, K, short,
                )
                if fig is not None:
                    trainer.logger.experiment.log(
                        {f"moe_analysis/chimp_capacities/{short}": wandb.Image(fig)}
                    )
                    plt.close(fig)

            elif logic in ("standard", "owa"):
                # Log empirical rank-slot utilization as a simple bar chart
                fig = self._build_rank_utilization_fig(name, K, short)
                if fig is not None:
                    trainer.logger.experiment.log(
                        {f"moe_analysis/rank_utilization/{short}": wandb.Image(fig)}
                    )
                    plt.close(fig)

        self._reset()
        gc.collect()
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Private builders
    # -----------------------------------------------------------------------

    def _build_fg_attribution(self, layer_name: str):
        """
        Build expert × FG attribution heatmap for one decoder layer.

        For every token position that belongs to a functional group in the
        decoded SMILES, record which K experts were selected.  Normalise
        per-expert to get P(FG | expert selected).
        """
        meta = self._layer_meta[layer_name]
        E = meta["num_experts"]
        indices_list = self._layer_indices[layer_name]

        if not indices_list or not self._smiles:
            return None, None

        counts = np.zeros((E, len(_FG_NAMES)), dtype=np.float64)

        sample_idx = 0
        for idx_batch in indices_list:   # [B, L, K]
            B, L, K = idx_batch.shape
            for b in range(B):
                if sample_idx >= len(self._smiles):
                    break
                smiles = self._smiles[sample_idx]
                sample_idx += 1
                if not smiles:
                    continue

                fg_pos = _rdkit_fg_positions(smiles)   # {FG_name: [char_idx]}

                for fg_name, char_positions in fg_pos.items():
                    fg_col = _FG_NAME_TO_IDX.get(fg_name, -1)
                    if fg_col < 0:
                        continue
                    for cpos in char_positions:
                        tok_pos = cpos + self.token_offset
                        if tok_pos >= L:
                            continue
                        for eid in idx_batch[b, tok_pos].tolist():
                            counts[int(eid), fg_col] += 1

        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        heatmap = counts / row_sums   # P(FG | expert)

        fig = plotting.create_expert_fg_heatmap(heatmap, _FG_NAMES, layer_name)

        table = wandb.Table(columns=["Expert_ID"] + _FG_NAMES)
        for eid in range(E):
            row = [f"E{eid}"] + [round(float(heatmap[eid, f]), 4) for f in range(len(_FG_NAMES))]
            table.add_data(*row)

        return fig, table

    def _build_umap(self) -> Optional[plt.Figure]:
        try:
            import umap as umap_lib
        except ImportError:
            print("[MoETestAnalyzer] umap-learn not installed; skipping UMAP.")
            return None

        all_outs = torch.cat(self._umap_outputs, dim=0).numpy()  # [N, K, D]
        all_idx  = torch.cat(self._umap_idx, dim=0).numpy()      # [N, K]
        N, K, D = all_outs.shape
        E = self._layer_meta[self._umap_layer]["num_experts"]

        # Per-token FG labels (from top-1 expert position alignment)
        fg_labels = []
        for i, (sample_i, tok_pos) in enumerate(self._umap_labels[:N]):
            smiles = self._smiles[sample_i] if sample_i < len(self._smiles) else ""
            label = "Other"
            if smiles:
                fg_pos = _rdkit_fg_positions(smiles)
                for fg_name, positions in fg_pos.items():
                    if tok_pos in positions:
                        label = fg_name
                        break
            fg_labels.append(label)

        # --- Expert-level UMAP: [N*K, D] colored by expert_id ---
        expert_vecs = all_outs.reshape(-1, D)
        expert_ids  = all_idx.reshape(-1).astype(int)
        max_pts = min(8000, expert_vecs.shape[0])
        if expert_vecs.shape[0] > max_pts:
            rng = np.random.RandomState(42)
            ch = rng.choice(expert_vecs.shape[0], max_pts, replace=False)
            expert_vecs = expert_vecs[ch]
            expert_ids  = expert_ids[ch]

        print(f"[MoETestAnalyzer] Running UMAP on {expert_vecs.shape[0]} expert-level points…")
        reducer1 = umap_lib.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
        emb1 = reducer1.fit_transform(expert_vecs)

        # --- Token-level UMAP: rank-0 expert output [N, D] colored by FG ---
        tok_vecs       = all_outs[:, 0, :]
        tok_expert_ids = all_idx[:, 0].astype(int)
        fg_arr         = np.array(fg_labels[:N])
        max_t = min(5000, tok_vecs.shape[0])
        if tok_vecs.shape[0] > max_t:
            rng2 = np.random.RandomState(42)
            ch2 = rng2.choice(tok_vecs.shape[0], max_t, replace=False)
            tok_vecs       = tok_vecs[ch2]
            tok_expert_ids = tok_expert_ids[ch2]
            fg_arr         = fg_arr[ch2]

        print(f"[MoETestAnalyzer] Running UMAP on {tok_vecs.shape[0]} token-level points…")
        reducer2 = umap_lib.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
        emb2 = reducer2.fit_transform(tok_vecs)

        return plotting.create_expert_umap_figure(
            emb1, expert_ids, E,
            emb2, tok_expert_ids, fg_arr, E,
            _short(self._umap_layer),
        )

    def _compute_entropy_gini(self, layer_name: str) -> Tuple[float, float]:
        indices_list = self._layer_indices[layer_name]
        if not indices_list:
            return 0.0, 0.0
        E = self._layer_meta[layer_name]["num_experts"]
        all_idx = torch.cat([x.reshape(-1) for x in indices_list], dim=0).float()
        counts = torch.histc(all_idx, bins=E, min=0, max=E - 1)
        probs = counts / (counts.sum() + 1e-9)
        entropy = float(-(probs * torch.log(probs + 1e-9)).sum())
        sp, _ = probs.sort()
        idx_t = torch.arange(1, E + 1, dtype=torch.float32)
        n_f = float(E)
        gini = float(((2 * idx_t - n_f - 1) * sp).sum() / (n_f * sp.sum() + 1e-9))
        return entropy, gini

    def _build_token_attribution(self, layer_name: str) -> Optional[plt.Figure]:
        """
        Expert × token-type attribution heatmap (rank-0 only, decoder layers).

        For every token position, the expert assigned rank-0 (highest gate
        confidence) is recorded.  Counts are accumulated per (expert, token
        category) and row-normalised to P(token_type | expert is rank-0).

        This is meaningful even in dense MoE because we condition on the
        gate's top choice, not on all-experts-fire.
        """
        meta = self._layer_meta[layer_name]
        E = meta["num_experts"]
        indices_list = self._layer_indices[layer_name]

        if not indices_list or not self._smiles:
            return None

        n_cats = len(SMILES_TOKEN_CATEGORIES)
        counts = np.zeros((E, n_cats), dtype=np.float64)

        sample_idx = 0
        for idx_batch in indices_list:   # [B, L, K]
            B, L, K = idx_batch.shape
            for b in range(B):
                if sample_idx >= len(self._smiles):
                    break
                smiles = self._smiles[sample_idx]
                sample_idx += 1
                if not smiles:
                    continue

                pos_to_cat = classify_smiles_positions(smiles)

                for tok_pos in range(L):
                    char_pos = tok_pos - self.token_offset
                    if char_pos < 0 or char_pos >= len(smiles):
                        continue
                    cat = pos_to_cat.get(char_pos, "other")
                    cat_idx = _CAT_TO_IDX.get(cat, _CAT_TO_IDX["other"])
                    # rank-0 expert only
                    top_expert = int(idx_batch[b, tok_pos, 0])
                    counts[top_expert, cat_idx] += 1

        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        heatmap = counts / row_sums   # P(token_type | expert is rank-0)

        return plotting.create_expert_fg_heatmap(
            heatmap, SMILES_TOKEN_CATEGORIES, f"{layer_name} (rank-0 token type)"
        )

    def _build_rank_utilization_fig(self, layer_name: str, K: int, display_name: str):
        """
        For standard/OWA: show empirical routing frequency at each top-k rank slot.
        Rank 0 = the expert with highest gate logit, rank K-1 = lowest.
        """
        indices_list = self._layer_indices[layer_name]
        if not indices_list:
            return None
        E = self._layer_meta[layer_name]["num_experts"]
        all_idx_flat = torch.cat([x.reshape(-1, K) for x in indices_list], dim=0)  # [N_tokens, K]

        # Count how often each expert appears at each rank slot
        rank_expert = np.zeros((K, E), dtype=np.float64)
        for rank in range(K):
            slot_ids = all_idx_flat[:, rank].float()
            counts = torch.histc(slot_ids, bins=E, min=0, max=E - 1).numpy()
            rank_expert[rank] = counts / (counts.sum() + 1e-9)

        fig, ax = plt.subplots(figsize=(max(6, E * 0.7 + 1), max(4, K * 0.6 + 1.5)))
        import seaborn as sns
        sns.heatmap(
            rank_expert,
            ax=ax,
            xticklabels=[f"E{i}" for i in range(E)],
            yticklabels=[f"Rank {r}" for r in range(K)],
            cmap="YlOrRd",
            vmin=0.0,
            annot=True,
            fmt=".2f",
            linewidths=0.3,
            cbar_kws={"label": "Fraction of tokens"},
        )
        ax.set_title(f"Expert Utilization per Rank Slot  |  {display_name}", fontsize=10)
        ax.set_xlabel("Expert ID")
        ax.set_ylabel("Rank Slot (0 = highest gate logit)")
        plt.tight_layout()
        return fig


# -----------------------------------------------------------------------
# Utility
# -----------------------------------------------------------------------

def _short(layer_name: str) -> str:
    """Compact layer name for W&B keys and plot titles."""
    return (
        layer_name
        .replace('transformer_encoder.layers.', 'Enc')
        .replace('transformer_decoder.layers.', 'Dec')
        .replace('.feed_forward', '')
    )
