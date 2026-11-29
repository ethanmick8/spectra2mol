import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Optional, Dict
import abc
from omegaconf import DictConfig
from hydra.utils import instantiate
from functools import partial
from torch.optim.lr_scheduler import SequentialLR, LinearLR, ReduceLROnPlateau
import wandb
from torchjd.aggregation import UPGrad
from torchjd.autojac import mtl_backward

from ..inference.generation import generate
from ..utils.tokenization import TokenizerWrapper
from .components.moe import MoEBlock
from .components.positional import SinusoidalPositionalEncoding, build_input_positional

def _maybe_instantiate(cfg: Any) -> Any:
    """Instantiate a Hydra config node; pass through anything already built."""
    return instantiate(cfg) if isinstance(cfg, (DictConfig, dict)) else cfg

class BaseSmilesTransformer(pl.LightningModule):
    def __init__(
        self,
        # arch specs
        d_model: int,
        num_heads: int,
        encoder_lr: float,
        use_differential_lr: bool,
        optimizer: Any,
        lr_scheduler: Any,
        lr_warmup: int,
        encoder_depth: int,
        decoder_depth: int,
        testing_sample_num: int,
        smiles_embedding: Any,
        encoder_layer: Any,
        encoder: Any,
        tokenizer: Any,
        trained_vocab_path: str,
        loss_strategy: torch.nn.Module,
        moe_aux_loss_weight: float = 0.01,
        moe_diversity_loss_weight: float = 0.0,
        aux_warmdown_epochs: int = 0,
        aux_heads: Optional[Dict] = None,
        decoder_layer: Any = None,
        final_output_head: Any = None,
        formula_encoder: bool = False,
        formula_decoder: bool = False,
        formula_embedding: Optional[Any] = None,
        formula_mask_padding: bool = False,
        formula_mask_memory: bool = False,
        encoder_fusion: Optional[Any] = None,
        fusion_reg_loss: bool = False,
        evidence_choquet: Optional[Any] = None,
        coca_spectrum_only: bool = False,
        include_embed: bool = False,
        coca_encoder_depth: int = 0,
        coca_encoder_layer: Optional[Any] = None,
        coca_latent_dim: int = 512,
        coca_smiles_proj: Optional[Any] = None,
        coca_spectrum_proj: Optional[Any] = None,
        coca_spectrum_pool: Optional[Any] = None,
        coca_smiles_encoder: Optional[Any] = None,
        length_penalty_alpha: float = 0.7,
        decode_max_len: int = 100,
        test_attributions: bool = True,
        coca_smiles_pos_enc: bool = True,
        selection_metric: str = "val/gen_loss",
        val_greedy_top1: bool = False,
        val_greedy_max_samples: Optional[int] = None,
        capacity_lr_mult: float = 1.0,
        evidence_fg_weight: float = 0.0,
        **kwargs
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

        # --- GENERAL PARAMETERS ---

        self.d_model = d_model
        self.num_heads = num_heads
        self.encoder_lr = encoder_lr
        self.use_differential_lr = use_differential_lr
        self.optimizer_cfg = optimizer
        self.scheduler_cfg = lr_scheduler
        self.lr_warmup = lr_warmup
        self.decoder_depth = decoder_depth
        self.testing_sample_num = testing_sample_num
        self.length_penalty_alpha = length_penalty_alpha  # GNMT alpha for the final beam ranking
        self.decode_max_len = decode_max_len
        self.test_attributions = test_attributions  # attention / GradCAM maps at test time
        self.selection_metric = selection_metric  # LR-plateau monitor (match the trainer callbacks)
        self.formula_mask_padding = formula_mask_padding  # mask formula pad tokens in the encoder
        # also hide the formula pad tokens from the decoder's cross-attention (memory_key_padding_mask);
        # off by default: the runs before 2026-11-20 let the decoder attend to them (13-17% of its mass)
        self.formula_mask_memory = formula_mask_memory
        self._formula_pad_mask = None  # [B, F] bool, set by encode() when formula tokens lead the memory
        self.val_greedy_top1 = val_greedy_top1  # log val/top1_greedy (checkpoint selection metric)
        self.val_greedy_max_samples = val_greedy_max_samples  # per-epoch cap on greedy-decoded val samples
        self._val_greedy_seen = 0
        self.moe_aux_loss_weight = moe_aux_loss_weight
        self.moe_diversity_loss_weight = moe_diversity_loss_weight
        self._aux_warmdown_epochs = aux_warmdown_epochs

        # --- MODEL ARCHITECTURE ---

        # load main architectural modules
        self.smiles_embedding = _maybe_instantiate(smiles_embedding)
        _encoder_layer_template = _maybe_instantiate(encoder_layer)
        _encoder_template = _maybe_instantiate(encoder)
        _decoder_layer_template = _maybe_instantiate(decoder_layer)
        self.final_output_head = _maybe_instantiate(final_output_head)
        raw_tokenizer = _maybe_instantiate(tokenizer)
        self.loss_strategy = _maybe_instantiate(loss_strategy)
        self.tokenizer = TokenizerWrapper(raw_tokenizer, trained_vocab_path)
            
        # formula usage controller
        self.formula_encoder = formula_encoder
        self.formula_decoder = formula_decoder
        if formula_encoder or formula_decoder:
            self.formula_embedding = _maybe_instantiate(formula_embedding)
        else:
            self.formula_embedding = None
        
        # positional encoding setup — single knob fans out to the layer attention
        # (built inside each layer) and this model-level input encoding (Identity for rope).
        # Layers without a pos_enc attribute (e.g. MA's GatedEncoderLayer) handle position in the subclass.
        self.pos_enc = getattr(_encoder_layer_template, "pos_enc", None)
        self.input_positional = build_input_positional(
            self.pos_enc, self.d_model,
            max_len=kwargs.get("pos_max_len", 5000),
            dropout=kwargs.get("pos_dropout", 0.0),
        ) if self.pos_enc is not None else nn.Identity()
        
        self.encoder_depth = encoder_depth

        # main model internals; include_embed adds the patch embedding as an extra
        # (layer-0) source for encoder fusion, it does not add an encoder layer
        _enc_kwargs = {"include_embed": True} if include_embed else {}
        self.transformer_encoder = _encoder_template(_encoder_layer_template,
                                                     num_layers=self.encoder_depth, **_enc_kwargs)
        self.transformer_decoder = nn.TransformerDecoder(_decoder_layer_template,
                                                     num_layers=self.decoder_depth)
        
        # encoder fusion (if enabled; None otherwise so encode()/_shared_step can test it)
        self.encoder_fusion = _maybe_instantiate(encoder_fusion) if encoder_fusion else None
        # without fusion the decoder needs the final layer only, not the stacked layer outputs
        if self.encoder_fusion is None and getattr(self.transformer_encoder, "return_all_layers", False):
            self.transformer_encoder.return_all_layers = False
        self.fusion_reg_loss = fusion_reg_loss
        # CoCa contrastive latent from the spectrum part of the memory only: with formula tokens in the
        # memory the InfoNCE match is solvable from the formula alone, which starves the spectrum encoder
        self.coca_spectrum_only = coca_spectrum_only
        # Choquet over spectral-band evidence: extra memory tokens (components.fusion.EvidenceChoquet);
        # the config block is kept with enabled=false so it can be switched on from the command line
        self.evidence_choquet = None
        if evidence_choquet and evidence_choquet.get("enabled", True):
            ev = {k: v for k, v in evidence_choquet.items() if k != "enabled"}
            self.evidence_choquet = _maybe_instantiate(DictConfig(ev) if not isinstance(ev, DictConfig) else ev)
        # BCE of the first N_FG evidence concepts against the functional-group labels (training batches carry
        # them as batch[5] when data.compute_fg_labels): names the concepts, so their band interactions can be read
        self.evidence_fg_weight = evidence_fg_weight
        # learning-rate multiplier for every 2-additive Choquet capacity (fusion / evidence measures): with the
        # shared LR, randomly initialised pair terms barely move from their initial values
        self.capacity_lr_mult = capacity_lr_mult
        
        # CoCa contrastive alignment: unimodal SMILES encoder + InfoNCE against spectrum
        self._coca_enabled = coca_encoder_depth > 0
        # When a pluggable coca_smiles_encoder (e.g. frozen MolFormer) is supplied,
        # it owns the SMILES->latent path; the from-scratch coca_encoder/cls/proj
        # stack is skipped. The spectrum side (proj + pool) is built regardless.
        self.coca_smiles_encoder = None
        if self._coca_enabled:
            if coca_smiles_encoder is not None:
                self.coca_smiles_encoder = _maybe_instantiate(coca_smiles_encoder)
            else:
                self.coca_smiles_cls = nn.Parameter(torch.randn(d_model) * 0.02)
                # token order matters for SMILES: fixed sinusoidal positions on the tokens
                # (the CLS appended last carries none and attends to every token)
                self.coca_smiles_pos = (SinusoidalPositionalEncoding(d_model) if coca_smiles_pos_enc
                                        else nn.Identity())
                _coca_encoder_layer_template = _maybe_instantiate(coca_encoder_layer)
                self.coca_encoder = nn.TransformerEncoder(_coca_encoder_layer_template, coca_encoder_depth)
                self.coca_smiles_proj = _maybe_instantiate(coca_smiles_proj)
            self.coca_spectrum_proj = _maybe_instantiate(coca_spectrum_proj)
            self.coca_spectrum_pool = _maybe_instantiate(coca_spectrum_pool)
            self.coca_latent_dim = coca_latent_dim

        # MoE load-balancing aux loss is only worth computing when it is weighted
        # into the total loss — let each MoEBlock skip the histc/p_penalty work
        # otherwise (the dominant cost only on the standard/sparse paths).
        _aux_enabled = self.moe_aux_loss_weight > 0
        _moe_blocks = [m for m in self.modules() if isinstance(m, MoEBlock)]
        for _m in _moe_blocks:
            _m._aux_loss_enabled = _aux_enabled

        # Load balancing applies to every routed MoE (any expert_logic), so all
        # sparse variants share the same routing objective.
        self.use_moe_aux = bool(_moe_blocks)

        # Reject frozen routers: a gate that selects or orders experts but never
        # receives a gradient is a fixed random projection (hash-style routing).
        for _m in _moe_blocks:
            if (_m.gate_controls_output() and not _m.router_receives_gradient(_aux_enabled)
                    and not _m.allow_frozen_router):
                raise ValueError(
                    f"MoE router for expert_logic={_m.expert_logic!r} (top_k={_m.top_k}/"
                    f"{_m.num_experts}, l2_rank={_m.l2_rank}, gate_scale={_m.gate_scale}) "
                    "selects/orders experts but receives no gradient. Set gate_scale=True, "
                    "enable moe_aux_loss_weight for sparse routing, or set "
                    "allow_frozen_router=True for a frozen-router ablation."
                )

        # manual optimization for torchjd multi-task learning
        if self.loss_strategy.requires_manual_optimization:
            self.automatic_optimization = False

        # auxiliary prediction heads (optional)
        if aux_heads:
            if isinstance(aux_heads, DictConfig):
                self.aux_heads = nn.ModuleDict(
                    {k: instantiate(v) for k, v in aux_heads.items()}
                )
            else:
                self.aux_heads = nn.ModuleDict(aux_heads)
        else:
            self.aux_heads = nn.ModuleDict()

        # decoder-side auxiliary heads (optional; receive raw decoder_output [B, L, d_model])
        decoder_aux_heads = kwargs.get('decoder_aux_heads', None)
        if decoder_aux_heads:
            if isinstance(decoder_aux_heads, DictConfig):
                self.decoder_aux_heads = nn.ModuleDict(
                    {k: instantiate(v) for k, v in decoder_aux_heads.items()}
                )
            else:
                self.decoder_aux_heads = nn.ModuleDict(decoder_aux_heads)
        else:
            self.decoder_aux_heads = nn.ModuleDict()

        # consistency loss between paired encoder/decoder aux head representations
        self.consistency_pairs = list(kwargs.get('consistency_pairs', []))
        self.consistency_loss_weight = float(kwargs.get('consistency_loss_weight', 0.0))

    @abc.abstractmethod
    def encode(self, src, formula: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encoder component of the forward pass.
        Each subclass should implement its own encode logic.

        Returns
        -------
            torch.Tensor: encoded model memory
        """

    @abc.abstractmethod
    def decode(self, tgt, memory, formula: Optional[torch.Tensor] = None,
               past_key_values=None, use_cache=False) -> tuple:
        """
        Decoder component of the forward pass.
        Each subclass should implement its own decode logic.

        Returns
        -------
            tuple: (logits, attn_weights, decoder_output)
                decoder_output is the raw hidden states [B, L, d_model] before final_output_head,
                or None for models where it is unavailable (e.g. CLM bridge).
        """

    # --- SHARED METHODS ---

    def forward(self, src_spectrum, target, formula: Optional[torch.Tensor] = None):
        """
        Forward pass of the model.

        Returns
        -------
            tuple: (logits, attn_weights, memory)
        """
        memory = self.encode(src_spectrum, formula=formula)
        self._inject_encoder_signal()
        logits, attn_weights, decoder_output = self.decode(target, memory, formula=formula)
        return logits, attn_weights, memory, decoder_output

    def _memory_pad_mask(self, memory: torch.Tensor) -> Optional[torch.Tensor]:
        """Cross-attention key padding mask hiding the formula pad tokens at the front of the memory
        (None unless formula_mask_memory). Beam search repeats the memory per beam (repeat_interleave),
        so the mask is repeated the same way; tokens appended after the formula/patches stay visible."""
        fm = self._formula_pad_mask
        if not self.formula_mask_memory or fm is None:
            return None
        if memory.size(0) != fm.size(0):
            fm = fm.repeat_interleave(memory.size(0) // fm.size(0), dim=0)
        mask = torch.zeros(memory.size(0), memory.size(1), dtype=torch.bool, device=memory.device)
        mask[:, :fm.size(1)] = fm.to(memory.device)
        return mask

    def _collect_moe_aux_loss(self) -> torch.Tensor:
        """Sum load-balancing aux losses from all MoEBlock modules."""
        total = torch.tensor(0.0, device=self.device)
        for module in self.modules():
            if isinstance(module, MoEBlock) and module.current_aux_loss is not None:
                total = total + module.current_aux_loss
        return total

    def _inject_encoder_signal(self) -> None:
        """Push the encoder fusion's live layer-weight signal to all decoder MoEBlocks.

        Called after encode() and before decode() so each MoEBlock gate can
        condition on which encoder layers were important for this batch.
        No-op when encoder fusion is absent or no MoEBlock uses the signal.
        """
        fusion = getattr(self, 'encoder_fusion', None)
        if fusion is None or not hasattr(fusion, 'last_live_signal') or fusion.last_live_signal is None:
            return
        sig = fusion.last_live_signal  # [B, L_layers]
        for module in self.modules():
            if isinstance(module, MoEBlock) and module.num_encoder_layers > 0:
                module._enc_signal = sig

    def _rag_inject_train(self, memory: torch.Tensor) -> torch.Tensor:
        """Augment encoder memory with retrieved-SMILES soft tokens during training.

        Randomly skips injection with probability _rag_drop_prob so the decoder
        retains the ability to work from spectrum alone.
        No-op if _rag_train_retriever is not attached.

        Parameters
        ----------
        memory : [B, P, d_model] clean encoder output (spectrum-only)

        Returns
        -------
        [B, P+k, d_model] augmented memory, or original memory if skipped
        """
        retriever = getattr(self, "_rag_train_retriever", None)
        if retriever is None:
            return memory
        rag_k = getattr(self, "_rag_train_k", 5)
        if rag_k <= 0:
            return memory
        # Per-batch stochastic dropout of RAG context
        drop_prob = getattr(self, "_rag_drop_prob", 0.0)
        if drop_prob > 0 and torch.rand(1).item() < drop_prob:
            return memory

        with torch.no_grad():
            spec_emb = F.normalize(
                self.coca_spectrum_proj(self.coca_spectrum_pool(memory)), dim=-1
            ).detach().cpu().numpy()  # [B, D]

        retrieved = retriever.query(spec_emb, k=rag_k)
        ret_tokens = self._embed_retrieved_smiles(retrieved)  # [B, k, d_model]
        return torch.cat([memory, ret_tokens.to(memory.device)], dim=1)

    def _collect_moe_diversity_loss(self) -> torch.Tensor:
        """Average expert-diversity loss across all MoEBlock modules."""
        total = torch.tensor(0.0, device=self.device)
        count = 0
        for module in self.modules():
            if isinstance(module, MoEBlock):
                total = total + module.diversity_loss()
                count += 1
        return total / max(count, 1)

    def _coca_smiles_latent(self, smiles_tokens: torch.Tensor) -> torch.Tensor:
        """SMILES side of the CoCa alignment: [B, L] tokens -> [B, coca_latent_dim], L2-normalised.

        Shared by training (_coca_embed) and inference (_coca_embed_smiles_only) so both
        always embed SMILES identically. Gradients flow; callers detach as needed.
        """
        device = smiles_tokens.device
        if self.coca_smiles_encoder is not None:
            # Pluggable SMILES encoder (e.g. frozen MolFormer) with its own tokenizer:
            # decode project token IDs back to SMILES strings, then re-encode.
            # The project (WordLevel) tokenizer decodes to space-separated tokens
            # ("C C O"); strip spaces so MolFormer's SMILES tokenizer sees "CCO".
            smiles_strs = [s.replace(" ", "") for s in self.tokenizer.batch_decode(smiles_tokens)]
            return F.normalize(self.coca_smiles_encoder(smiles_strs, device=device), dim=-1)

        B, L = smiles_tokens.shape
        x = self.coca_smiles_pos(self.smiles_embedding(smiles_tokens))  # reuse the decoder embedding
        x = torch.cat([x, self.coca_smiles_cls.expand(B, 1, -1)], dim=1)
        Lp = L + 1
        mask = torch.triu(torch.ones(Lp, Lp, device=device, dtype=torch.bool), 1)
        mask[-1, :] = False                                 # CLS (last) attends to all text
        key_pad = torch.cat([smiles_tokens == self.tokenizer.pad_token_id,
                             torch.zeros(B, 1, dtype=torch.bool, device=device)], dim=1)
        x = self.coca_encoder(x, mask=mask, src_key_padding_mask=key_pad)
        return F.normalize(self.coca_smiles_proj(x[:, -1]), dim=-1)

    @torch.no_grad()
    def _coca_embed_smiles_only(self, smiles_tokens: torch.Tensor) -> torch.Tensor:
        """Project SMILES tokens through the CoCa unimodal path only (no spectrum).

        Returns [B, coca_latent_dim] L2-normalised, on CPU.
        Only meaningful when _coca_enabled=True.
        """
        return self._coca_smiles_latent(smiles_tokens).detach().cpu()

    def _coca_embed(self, smiles_tokens, memory):
        """Returns (smiles_latent, spectrum_latent), both L2-normalised [B, latent_dim].

        NOTE: no @torch.no_grad() here — the InfoNCE contrastive loss must back-prop
        into the projections (and, for the from-scratch path, coca_encoder). A frozen
        MolFormer backbone is held no-grad internally by MolFormerCocaEncoder.
        """
        s_lat = self._coca_smiles_latent(smiles_tokens)
        if self.coca_spectrum_only:
            memory = memory[:, getattr(self, "_n_memory_prefix", 0):]
        v_lat = F.normalize(self.coca_spectrum_proj(self.coca_spectrum_pool(memory)), dim=-1)
        return s_lat, v_lat

    ### GENERAL METHODS ###

    def _shared_step(self, batch, batch_idx, stage: str):
        spectra, smiles, formula_data = batch[0], batch[1], batch[2]
        # fragment weights present when CrossEntropyFragmentComp is the loss fn
        # (float32 tensor, mutually exclusive with isomer long tensor at batch[3])
        fragment_weights = None
        if len(batch) > 3 and isinstance(batch[3], torch.Tensor) and batch[3].dtype == torch.float32:
            fragment_weights = batch[3].to(self.device)

        # optionally using chemical formula (MAJOR CHANGE)
        formula = formula_data if (self.formula_encoder or self.formula_decoder) else None

        # RAG fine-tune path: encode -> inject soft tokens -> decode separately so
        # that the clean encoder memory is preserved for CoCa loss and aux heads.
        if getattr(self, "_rag_train_retriever", None) is not None and self.training:
            memory = self.encode(spectra, formula=formula)
            self._inject_encoder_signal()
            memory_aug = self._rag_inject_train(memory)
            logits, attn_weights, decoder_output = self.decode(
                smiles[:, :-1], memory_aug, formula=formula
            )
        else:
            logits, attn_weights, memory, decoder_output = self(spectra, smiles[:, :-1], formula=formula)

        # calculate loss on computed outputs
        outputs = {"logits": logits}
        if self._coca_enabled:
            outputs["smiles_latent"], outputs["spectrum_latent"] = self._coca_embed(smiles, memory)
        result_dict = self.loss_strategy(outputs, batch, batch_idx)

        # apply per-example fragment weighting and reduce to scalar
        ce = result_dict['loss']
        if ce.dim() == 1:
            if fragment_weights is not None:
                result_dict['loss'] = (fragment_weights * ce).sum() / fragment_weights.sum()
            else:
                result_dict['loss'] = ce.mean()

        # Generation (captioning) loss alone: the model-selection / early-stopping /
        # LR-plateau metric, comparable across models whatever extra losses they add
        # (contrastive, aux heads, MoE/Choquet regularisers are excluded).
        for _k in ("caption_loss", "ce_loss"):
            if _k in result_dict:
                result_dict['gen_loss'] = result_dict[_k].detach()
                break
        else:
            result_dict['gen_loss'] = result_dict['loss'].detach()

        # auxiliary prediction heads (training only, with linear warmdown)
        if self.training and (self.aux_heads or self.decoder_aux_heads):
            # decay multiplier: 1.0 at epoch 0 → 0.0 at aux_warmdown_epochs
            warmdown = getattr(self, '_aux_warmdown_epochs', 0)
            if warmdown > 0:
                progress = min(self.current_epoch / warmdown, 1.0)
                decay = 1.0 - progress
            else:
                decay = 1.0

            # Use the CLS token output if the encoder produced one (SmilesViT with
            # use_cls_token=True), otherwise fall back to mean-pooling over memory.
            pooled = getattr(self, '_cls_output', None)
            if pooled is None:
                pooled = memory.mean(dim=1)  # [B, d_model]
            enc_preds = {}
            for name, head in self.aux_heads.items():
                pred = head(pooled)
                enc_preds[name] = pred
                aux = head.compute_loss(pred, batch)
                scaled_weight = head.weight * decay
                result_dict['loss'] = result_dict['loss'] + scaled_weight * aux
                result_dict[f'aux_{name}'] = aux

            dec_preds = {}
            if decoder_output is not None:
                for name, head in self.decoder_aux_heads.items():
                    pred = head(decoder_output)
                    dec_preds[name] = pred
                    aux = head.compute_loss(pred, batch)
                    scaled_weight = head.weight * decay
                    result_dict['loss'] = result_dict['loss'] + scaled_weight * aux
                    result_dict[f'dec_aux_{name}'] = aux

            if self.consistency_loss_weight > 0.0:
                for enc_name, dec_name in self.consistency_pairs:
                    if enc_name in enc_preds and dec_name in dec_preds:
                        enc_rep = F.normalize(enc_preds[enc_name], dim=-1)
                        dec_rep = F.normalize(dec_preds[dec_name], dim=-1)
                        c_loss = (1 - (enc_rep * dec_rep).sum(dim=-1)).mean()
                        result_dict['loss'] = result_dict['loss'] + self.consistency_loss_weight * decay * c_loss
                        result_dict[f'aux_consistency_{enc_name}_{dec_name}'] = c_loss

        # Evidence concepts supervised by functional-group labels (training only)
        if (self.training and self.evidence_fg_weight > 0 and self.evidence_choquet is not None
                and len(batch) >= 6 and batch[5] is not None):
            target = batch[5].float()
            c = self.evidence_choquet.live_concepts[:, :target.size(1)].float().clamp(1e-6, 1 - 1e-6)
            fg_loss = -(target * c.log() + (1 - target) * (1 - c).log()).mean()
            result_dict['loss'] = result_dict['loss'] + self.evidence_fg_weight * fg_loss
            result_dict['aux_evidence_fg'] = fg_loss.detach()

        # Encoder fusion Choquet regularisation (L1 on the normalised interaction terms)
        if self.fusion_reg_loss and self.encoder_fusion is not None:
            choquet_reg_loss = self.encoder_fusion.regularization_loss()
            if choquet_reg_loss is not None:
                result_dict['loss'] = result_dict['loss'] + choquet_reg_loss
                result_dict['choquet_reg_loss'] = choquet_reg_loss

        # MoE Choquet interaction sparsity (chimp_pair_l1 > 0)
        moe_reg = [r for m in self.modules() if isinstance(m, MoEBlock)
                   for r in [m.regularization_loss()] if r is not None]
        if moe_reg:
            moe_reg_loss = torch.stack(moe_reg).sum()
            result_dict['loss'] = result_dict['loss'] + moe_reg_loss
            result_dict['moe_reg_loss'] = moe_reg_loss

        # Fuzzy-gate diagnostic: weight of log-membership in the router logits
        # (hybrid mode: -> 0 means the gate has fallen back to the crisp linear router)
        fuzzy_alphas = [m.fuzzy_gate.alpha.detach() for m in self.modules()
                        if isinstance(m, MoEBlock) and m.fuzzy_gate is not None]
        if fuzzy_alphas:
            result_dict['moe_fuzzy_alpha'] = torch.stack(fuzzy_alphas).mean()

        # MoE load-balancing auxiliary loss
        if self.use_moe_aux:
            moe_aux = self._collect_moe_aux_loss()
            if moe_aux != 0:
                result_dict['loss'] = result_dict['loss'] + self.moe_aux_loss_weight * moe_aux
                result_dict['aux_moe_loss'] = moe_aux

        # MoE expert-diversity loss: penalise aligned output-projection weights
        if self.moe_diversity_loss_weight > 0:
            div_loss = self._collect_moe_diversity_loss()
            result_dict['loss'] = result_dict['loss'] + self.moe_diversity_loss_weight * div_loss
            result_dict['moe_diversity_loss'] = div_loss

        # log everything else automatically
        log_metrics = {f"{stage}/{k}": v for k, v in result_dict.items()}

        self.log_dict(
            log_metrics,
            on_step=(stage == "train"),
            on_epoch=True,
            prog_bar=True
        )

        # add additional stuff for callbacks
        if stage in ["test", "val"]:
            result_dict['preds'] = logits.argmax(-1)
            result_dict['targets'] = smiles
            result_dict['spectra'] = spectra
            result_dict['attn_weights'] = attn_weights

        if stage == "train" and self.loss_strategy.requires_manual_optimization: # torchJD
            opt = self.optimizers()
            # individual component losses (exclude aggregated 'loss' and moe regularizer)
            # reduce any (B,) tensors with fragment weighting before handing to torchjd
            mt_losses = []
            for k, v in result_dict.items():
                if (k not in ('loss', 'aux_moe_loss') and k.endswith('loss') and isinstance(v, torch.Tensor)
                        and v.requires_grad):  # task losses only, not logged diagnostics
                    if v.dim() == 1:
                        v = (fragment_weights * v).sum() / fragment_weights.sum() \
                            if fragment_weights is not None else v.mean()
                    mt_losses.append(v)
            opt.zero_grad()
            mtl_backward(losses=mt_losses,
                        features=memory, aggregator=UPGrad())
            opt.step()
        else:
            return result_dict

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, stage="train")

    def on_validation_epoch_start(self):
        self._val_greedy_seen = 0

    def validation_step(self, batch, batch_idx):
        result = self._shared_step(batch, batch_idx, stage="val")
        cap = self.val_greedy_max_samples
        if self.val_greedy_top1 and (cap is None or self._val_greedy_seen < cap):
            self._val_greedy_seen += len(batch[0])
            self._log_val_greedy_top1(batch)
        return result

    @torch.no_grad()
    def _log_val_greedy_top1(self, batch):
        """Greedy-decoded top-1 accuracy (molecule identity, as at test time) on a validation batch.

        Default checkpoint-selection and early-stopping metric (model.checkpoint_metric); val/gen_loss
        bottoms out epochs before Top-1 peaks. Alberts et al. (2025) also select on greedy validation Top-1.
        """
        from matformer.utils.chem_identity import molecule_key
        spectra, smiles_true, formula_data = batch[0], batch[1], batch[2]
        formula = formula_data if (self.formula_encoder or self.formula_decoder) else None
        memory = self.encode(spectra, formula=formula)
        self._inject_encoder_signal()
        if (formula is not None and self.formula_decoder and not self.formula_encoder and self.formula_embedding is not None):
            memory = torch.cat([memory, self.formula_embedding(formula)], dim=1)
        preds, _ = generate(decode_step_fn=self.decode, memory=memory, tokenizer=self.tokenizer,
                            do_sample=False, num_beams=1, max_len=self.decode_max_len,
                            length_penalty_alpha=self.length_penalty_alpha)
        pred_smiles = self.tokenizer.batch_decode(preds[:, 0, :], skip_special_tokens=True)
        true_smiles = self.tokenizer.batch_decode(smiles_true, skip_special_tokens=True)
        hits = [molecule_key(p.replace(' ', '')) is not None
                and molecule_key(p.replace(' ', '')) == molecule_key(t.replace(' ', ''))
                for p, t in zip(pred_smiles, true_smiles)]
        self.log("val/top1_greedy", sum(hits) / len(hits), on_step=False, on_epoch=True,
                 batch_size=len(hits), sync_dist=True)

    def on_test_start(self):
        if hasattr(self, 'transformer_decoder'):
            for layer in self.transformer_decoder.layers:
                if hasattr(layer, 'need_weights'):
                    layer.need_weights = True

    def on_test_end(self):
        if hasattr(self, 'transformer_decoder'):
            for layer in self.transformer_decoder.layers:
                if hasattr(layer, 'need_weights'):
                    layer.need_weights = False

    def on_predict_start(self):
        if hasattr(self, 'transformer_decoder'):
            for layer in self.transformer_decoder.layers:
                if hasattr(layer, 'need_weights'):
                    layer.need_weights = True

    def on_predict_end(self):
        if hasattr(self, 'transformer_decoder'):
            for layer in self.transformer_decoder.layers:
                if hasattr(layer, 'need_weights'):
                    layer.need_weights = False

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        spectra, smiles_targets, sto_targets, frag = batch[0], batch[1], batch[2], batch[3]
        smiles_preds, attn_weights, gradcam, attn_gradcam = self.predict_step(batch, batch_idx)

        # Re-encode to surface pooled memory for embedding-space visualisations.
        # predict_step computes memory internally but does not return it; this second
        # call is cheap relative to beam search and keeps predict_step's interface stable.
        formula = sto_targets if (self.formula_encoder or self.formula_decoder) else None
        memory = self.encode(spectra, formula=formula)
        encoder_emb = memory.mean(dim=1).detach().cpu()  # [B, d_model]

        # Single decode pass on target SMILES to get the SMILES-side embedding.
        # Uses masked mean-pool over non-padding decoder hidden states.
        smiles_emb = None
        smiles_input = smiles_targets[:, :-1]  # strip EOS, mirrors training input
        _, _, decoder_out = self.decode(smiles_input, memory, formula=formula)
        if decoder_out is not None:
            pad_id = getattr(self.tokenizer, 'pad_token_id', 0)
            pad_mask = (smiles_input != pad_id).unsqueeze(-1).float()  # [B, L, 1]
            smiles_emb = (
                (decoder_out * pad_mask).sum(1) / pad_mask.sum(1).clamp(min=1)
            ).detach().cpu()  # [B, d_model]

        # CoCa projected latents — only computed when CoCa is enabled (SMILES-only).
        coca_spectrum_emb, coca_smiles_emb = None, None
        if self._coca_enabled:
            # _coca_embed signature is (smiles_tokens, memory) -> (smiles_lat, spectrum_lat).
            # (Pass order/return order must match _shared_step; the old commented variant
            # used the reverse convention.)
            # _coca_embed returns on-device tensors (needed with grad in _shared_step);
            # detach to CPU here for the test-time embedding collection / UMAP.
            coca_smiles_emb, coca_spectrum_emb = self._coca_embed(smiles_targets, memory)
            coca_smiles_emb = coca_smiles_emb.detach().cpu()
            coca_spectrum_emb = coca_spectrum_emb.detach().cpu()

        outputs = {
            "preds": smiles_preds,
            "scores": getattr(self, "_last_beam_scores", None),
            "targets": smiles_targets,
            "spectra": spectra,
            "attn_weights": attn_weights,
            "gradcam": gradcam,
            "attn_gradcam": attn_gradcam,
            "encoder_emb": encoder_emb,
            "smiles_emb": smiles_emb,
            "coca_spectrum_emb": coca_spectrum_emb,
            "coca_smiles_emb":   coca_smiles_emb,
        }

        return outputs

    def _rerank_by_formula(
        self,
        preds: torch.Tensor,   # [B, K, L]
        scores: torch.Tensor,  # [B, K]
        memory: torch.Tensor,  # [B, P, d]
    ) -> tuple:
        """Re-order beams with a three-tier priority:

          1. Valid SMILES + formula matches predicted formula  (+1e6 bonus)
          2. Valid SMILES, formula does not match              (no bonus)
          3. Invalid SMILES                                    (-1e6 penalty)

        Validity filtering is always active — invalid beams are always pushed
        below valid ones regardless of whether a formula_regression head exists.
        Formula reranking additionally activates when a head named
        'formula_regression' is present in self.aux_heads.
        """
        from rdkit import Chem as _Chem
        from ..utils.aux_heads import FormulaRegressionHead

        B, K, L = preds.shape

        formula_head = self.aux_heads._modules.get("formula_regression", None)

        # Predict formula counts when the head is available
        pred_counts = None
        if formula_head is not None:
            pooled = getattr(self, "_cls_output", None)
            if pooled is None:
                pooled = memory.mean(dim=1)
            pred_counts = formula_head(pooled).round().long().clamp(min=0)  # [B, 10]

        score_delta = scores.new_zeros(B, K)
        for b in range(B):
            target_counts = pred_counts[b].cpu() if pred_counts is not None else None
            decoded = self.tokenizer.batch_decode(preds[b], skip_special_tokens=True)
            for k, smi in enumerate(decoded):
                smi = smi.replace(" ", "")
                beam_counts = FormulaRegressionHead.smiles_to_counts(smi)
                if beam_counts is None:
                    # invalid SMILES — sink below all valid beams
                    score_delta[b, k] = -1e6
                elif target_counts is not None and torch.equal(target_counts, beam_counts):
                    # valid + formula match — float to top
                    score_delta[b, k] = 1e6

        boosted = scores + score_delta
        _, rerank_idx = boosted.sort(dim=-1, descending=True)
        preds_new  = preds.gather(1, rerank_idx.unsqueeze(-1).expand(-1, -1, L))
        scores_new = scores.gather(1, rerank_idx)
        return preds_new, scores_new

    def _embed_retrieved_smiles(
        self, retrieved: list[list[str]]
    ) -> torch.Tensor:
        """Embed retrieved SMILES as soft memory tokens via masked mean-pool.

        Produces token-embedding mean-pools in d_model space that the decoder
        can cross-attend to as additional context.  This is intentionally lightweight
        — the primary retrieval benefit is delivered by _rerank_by_coca_score which
        scores beams directly in the CoCa latent space.

        Parameters
        ----------
        retrieved : list[list[str]] — B lists, each with k SMILES strings

        Returns
        -------
        torch.Tensor [B, k, d_model] on the model's device
        """
        device = next(self.parameters()).device
        B = len(retrieved)
        k = max((len(lst) for lst in retrieved), default=0)
        if k == 0:
            return torch.zeros(B, 0, self.d_model, device=device)

        pad_id = getattr(self.tokenizer, "pad_token_id", 0)
        bos_id = getattr(self.tokenizer, "bos_token_id", 1)
        eos_id = getattr(self.tokenizer, "eos_token_id", 2)

        # Flatten to [B*k] SMILES, padding shorter lists with the first entry
        flat_smiles: list[str] = []
        for lst in retrieved:
            padded = list(lst) + [lst[0]] * (k - len(lst)) if lst else [""] * k
            flat_smiles.extend(padded)

        # Tokenise and pad to a uniform length
        all_ids: list[list[int]] = []
        for smi in flat_smiles:
            try:
                ids = list(self.tokenizer.encode(smi))
            except Exception:
                ids = []
            if not ids or ids[0] != bos_id:
                ids = [bos_id] + ids
            if not ids or ids[-1] != eos_id:
                ids = ids + [eos_id]
            all_ids.append(ids)

        max_len = max(len(ids) for ids in all_ids)
        tokens = torch.full(
            (B * k, max_len), pad_id, dtype=torch.long, device=device
        )
        for i, ids in enumerate(all_ids):
            tokens[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

        with torch.no_grad():
            embedded = self.smiles_embedding(tokens)  # [B*k, max_len, d_model]
            pad_mask = (tokens != pad_id).float().unsqueeze(-1)  # [B*k, max_len, 1]
            pooled = (embedded * pad_mask).sum(1) / pad_mask.sum(1).clamp(min=1)
            # pooled: [B*k, d_model]

        return pooled.view(B, k, self.d_model)  # [B, k, d_model]

    def _rerank_by_rag(
        self,
        preds: torch.Tensor,              # [B, K, L]
        scores: torch.Tensor,             # [B, K]
        retrieved_smiles: list[list[str]], # B × k retrieved SMILES
    ) -> tuple:
        """Boost beam scores by max Tanimoto similarity to retrieved neighbors.

        Higher Tanimoto to at least one retrieved molecule → higher score → ranked earlier.
        Only active when rag_rerank_weight > 0 (checked by caller).
        """
        from rdkit import Chem as _Chem
        from rdkit.Chem import AllChem, DataStructs

        rag_weight = getattr(self, "rag_rerank_weight", 0.0)
        B, K, L = preds.shape

        # Pre-compute retrieved fingerprints per batch item
        ref_fps_per_b: list[list] = []
        for smiles_list in retrieved_smiles:
            fps: list = []
            for smi in smiles_list:
                mol = _Chem.MolFromSmiles(smi)
                fps.append(
                    AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
                    if mol is not None else None
                )
            ref_fps_per_b.append([fp for fp in fps if fp is not None])

        score_delta = scores.new_zeros(B, K)
        for b in range(B):
            ref_fps = ref_fps_per_b[b]
            if not ref_fps:
                continue
            decoded = self.tokenizer.batch_decode(preds[b], skip_special_tokens=True)
            for k_idx, smi in enumerate(decoded):
                mol = _Chem.MolFromSmiles(smi.replace(" ", ""))
                if mol is None:
                    continue
                beam_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
                sims = DataStructs.BulkTanimotoSimilarity(beam_fp, ref_fps)
                score_delta[b, k_idx] = float(max(sims))

        boosted = scores + rag_weight * score_delta
        _, rerank_idx = boosted.sort(dim=-1, descending=True)
        preds_new = preds.gather(1, rerank_idx.unsqueeze(-1).expand(-1, -1, L))
        scores_new = scores.gather(1, rerank_idx)
        return preds_new, scores_new

    def _rerank_by_coca_score(
        self,
        preds: torch.Tensor,   # [B, K, L]
        scores: torch.Tensor,  # [B, K]
        memory: torch.Tensor,  # [B, P, d_model] — clean spectrum-only encoder memory
    ) -> tuple:
        """Re-rank beams by cosine similarity in the CoCa shared latent space.

        For each beam candidate the SMILES is encoded through the CoCa unimodal
        path (_coca_embed_smiles_only) and its cosine similarity to the spectrum's
        CoCa embedding is computed.  Beam scores are boosted proportionally.

        This directly leverages the discriminability learned by the InfoNCE objective
        (the same property that produces high R@1/R@5/R@10 retrieval scores) without
        injecting any foreign tokens into encoder memory.

        Controlled by rag_coca_weight (set by TestSmilesLogger when > 0).
        """
        B, K, L = preds.shape
        coca_weight = getattr(self, "rag_coca_weight", 0.0)

        with torch.no_grad():
            # Spectrum side: [B, coca_latent_dim] L2-normalised
            spec_lat = F.normalize(
                self.coca_spectrum_proj(self.coca_spectrum_pool(memory)), dim=-1
            )  # stays on model device

            # SMILES side: encode all B×K beams through the unimodal path
            flat_preds = preds.view(B * K, L)                    # [B*K, L]
            smiles_lat = self._coca_embed_smiles_only(flat_preds) # [B*K, D] cpu
            smiles_lat = smiles_lat.to(memory.device).view(B, K, -1)  # [B, K, D]

            # Cosine similarity: both sides are L2-normalised → dot product suffices
            cos_sim = (spec_lat.unsqueeze(1) * smiles_lat).sum(dim=-1)  # [B, K]

        boosted = scores + coca_weight * cos_sim
        _, rerank_idx = boosted.sort(dim=-1, descending=True)
        preds_new = preds.gather(1, rerank_idx.unsqueeze(-1).expand(-1, -1, L))
        scores_new = scores.gather(1, rerank_idx)
        return preds_new, scores_new

    def predict_step(self, batch, batch_idx):
        spectra, smiles_true, formula_data, frag = batch[0], batch[1], batch[2], batch[3]
        formula = formula_data if (self.formula_encoder or self.formula_decoder) else None
        memory = self.encode(spectra, formula=formula)
        self._inject_encoder_signal()

        if (formula is not None and self.formula_decoder and not self.formula_encoder and self.formula_embedding is not None):
            formula_tokens = self.formula_embedding(formula)          # [B, 10,d_model]
            memory = torch.cat([memory, formula_tokens], dim=1)       # [B, N+10,d_model]

        # Snapshot memory before RAG augmentation so that attention/GradCAM
        # maps stay aligned to spectrum (+ optional formula) positions only.
        memory_for_attn = memory

        # RAG: augment encoder memory with retrieved neighbor SMILES
        _rag_retrieved: list[list[str]] | None = None
        rag_retriever = getattr(self, "rag_retriever", None)
        if self._coca_enabled and rag_retriever is not None:
            rag_k = getattr(self, "rag_k", 5)
            if rag_k > 0:
                spec_emb = F.normalize(
                    self.coca_spectrum_proj(self.coca_spectrum_pool(memory)), dim=-1
                ).detach().cpu().numpy()                              # [B, D]
                _rag_retrieved = rag_retriever.query(spec_emb, k=rag_k)
                ret_tokens = self._embed_retrieved_smiles(_rag_retrieved)  # [B, k, d_model]
                memory = torch.cat([memory, ret_tokens.to(memory.device)], dim=1)

        preds, scores = generate(
            decode_step_fn=self.decode, # decode receives formula=None (memory was already augmented)
            memory=memory,
            tokenizer=self.tokenizer,
            do_sample=False,
            num_beams=self.testing_sample_num,
            max_len=self.decode_max_len,
            temperature=1.0,
            length_penalty_alpha=self.length_penalty_alpha,
        )

        # Re-rank beams by predicted formula when FormulaRegressionHead is active
        preds, scores = self._rerank_by_formula(preds, scores, memory)
        self._last_beam_scores = scores  # read by test_step (exported with the predictions)

        # RAG re-ranking: boost beams by Tanimoto similarity to retrieved neighbors
        if _rag_retrieved is not None and getattr(self, "rag_rerank_weight", 0.0) > 0:
            preds, scores = self._rerank_by_rag(preds, scores, _rag_retrieved)

        # Switch back to spectrum-only memory for all subsequent attn / GradCAM passes
        memory = memory_for_attn

        # CoCa beam scoring: re-rank using cosine similarity in the shared latent space.
        # Uses memory_for_attn (spectrum-only) so coca_spectrum_pool sees only patches.
        # No retrieval index required — operates purely on the model's own CoCa components.
        if self._coca_enabled and getattr(self, "rag_coca_weight", 0.0) > 0:
            preds, scores = self._rerank_by_coca_score(preds, scores, memory)

        if not self.test_attributions:  # attention / GradCAM maps are optional extras
            return preds, None, None, None

        # single decode pass on top-1 beam to get clean attention maps
        top1 = preds[:, 0, :]  # [batch_size, seq_len]
        _, attn_weights, _ = self.decode(top1, memory)
        # attn_weights: [batch_size, seq_len, num_patches] or None

        # GradCAM: gradient of total cross-attention w.r.t. the raw spectrum.
        # Re-runs encode+decode inside torch.enable_grad() even though this step
        # is called from within Lightning's no_grad context.
        # Result: [batch_size, spectra_len] gradient-magnitude attribution map.
        # Lightning wraps predict_step in torch.inference_mode(), which is
        # stronger than no_grad and cannot be exited by enable_grad() alone.
        # inference_mode(mode=False) explicitly exits that context so that
        # autograd can track the second forward pass.
        gradcam = None
        attn_gradcam = None
        if attn_weights is not None:
            # autocast must also be disabled: it caches fp16 weight casts from the
            # earlier inference-mode forward passes as inference tensors.  Leaving
            # autocast active while exiting inference_mode causes F.linear to try
            # to save those inference tensors for backward → RuntimeError.
            with torch.inference_mode(mode=False), torch.enable_grad(), \
                    torch.autocast('cuda', enabled=False):
                spec_input = spectra.detach().clone().float().requires_grad_(True)
                formula_grad = formula.clone() if formula is not None else None
                mem_grad = self.encode(spec_input, formula=formula_grad)
                if (formula_grad is not None and self.formula_decoder and not self.formula_encoder and self.formula_embedding is not None):
                    ft = self.formula_embedding(formula_grad)
                    mem_grad = torch.cat([mem_grad, ft], dim=1)
                _, attn_grad, _ = self.decode(top1.detach().clone(), mem_grad)
                if attn_grad is not None:
                    attn_grad.sum().backward()
                    # |grad|: how sensitive total cross-attention is to each spectrum point
                    gradcam = spec_input.grad.abs().detach().cpu()

            # Attention GradCAM: sharpen attn_weights by how much each encoder
            # memory position drives the predicted sequence.
            # patch_importance = ||∂(log p(top1)) / ∂(encoder_memory)||
            with torch.inference_mode(mode=False), torch.enable_grad(), \
                    torch.autocast('cuda', enabled=False):
                mem_leaf = memory.detach().clone().float().requires_grad_(True)
                logits_g, _, _ = self.decode(top1.detach().clone(), mem_leaf)
                # Sequence confidence: sum of log-softmax scores for predicted tokens
                T = min(logits_g.size(1) - 1, top1.size(1) - 1)
                if T > 0:
                    tgt = top1.detach().clone()[:, 1:T + 1].clamp(0, logits_g.size(-1) - 1)
                    lp = F.log_softmax(logits_g[:, :T, :], dim=-1)
                    lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().backward()
                    patch_imp = mem_leaf.grad.norm(dim=-1)  # [B, P]
                    attn_gradcam = (
                        attn_weights.detach().to(patch_imp.device)
                        * patch_imp.unsqueeze(1)   # [B, 1, P] broadcast over seq
                    ).cpu()

        return preds, attn_weights, gradcam, attn_gradcam

    def configure_optimizers(self):
        params_to_optimize = self._get_param_groups()

        # Instantiate Optimizer
        if isinstance(self.optimizer_cfg, DictConfig):
            optimizer_partial = instantiate(self.optimizer_cfg)
            optimizer = optimizer_partial(params=params_to_optimize)
        else:
            optimizer = self.optimizer_cfg(params=params_to_optimize)

        # Instantiate the "Main" Scheduler
        if isinstance(self.scheduler_cfg, DictConfig):
            scheduler_partial = instantiate(self.scheduler_cfg)
            import inspect
            sig = inspect.signature(scheduler_partial.func if hasattr(scheduler_partial, 'func') else scheduler_partial)

            # Hydra merges lr_scheduler dicts from base configs, so the partial may carry
            # keys (e.g. max_lr, pct_start) that belong to a different scheduler class.
            # Strip any bound kwargs that the target class doesn't actually accept.
            if hasattr(scheduler_partial, 'func') and hasattr(scheduler_partial, 'keywords'):
                stale = {k for k in scheduler_partial.keywords if k not in sig.parameters}
                if stale:
                    scheduler_partial = partial(
                        scheduler_partial.func,
                        **{k: v for k, v in scheduler_partial.keywords.items() if k not in stale}
                    )

            extra_kwargs = {}
            if 'total_steps' in sig.parameters:
                extra_kwargs['total_steps'] = self.trainer.estimated_stepping_batches
                # OneCycleLR supports per-group max_lr as a list; override when
                # differential LR is active so the encoder group gets a lower peak.
                if (getattr(self.hparams, 'use_differential_lr', False)
                        and 'max_lr' in sig.parameters
                        and len(optimizer.param_groups) > 1):
                    head_lr = optimizer.param_groups[0]['lr']
                    encoder_lr = optimizer.param_groups[1]['lr']
                    extra_kwargs['max_lr'] = [head_lr, encoder_lr]
            main_scheduler = scheduler_partial(optimizer=optimizer, **extra_kwargs)
        else:
            main_scheduler = self.scheduler_cfg(optimizer=optimizer)

        # Train-to-convergence: per-step linear warm-up, then the plateau scheduler steps
        # once per epoch on the selection metric (two schedulers; LinearLR is chainable).
        if isinstance(main_scheduler, ReduceLROnPlateau):
            schedulers = []
            if getattr(self, 'lr_warmup', 0) > 0:
                schedulers.append({
                    "scheduler": LinearLR(optimizer, start_factor=0.01, end_factor=1.0,
                                          total_iters=self.lr_warmup),
                    "interval": "step", "frequency": 1, "name": "lr_warmup",
                })
            schedulers.append({
                "scheduler": main_scheduler, "interval": "epoch", "frequency": 1,
                "monitor": self.selection_metric, "strict": True, "name": "lr_plateau",
            })
            return [optimizer], schedulers

        # OneCycleLR carries its own warm-up
        if 'total_steps' in sig.parameters if isinstance(self.scheduler_cfg, DictConfig) else False:
            return {"optimizer": optimizer, "lr_scheduler": {
                "scheduler": main_scheduler, "interval": "step", "frequency": 1}}

        # Conditionally wrap with SequentialLR for warmup
        if hasattr(self, 'lr_warmup') and self.lr_warmup > 0:
            warmup_scheduler = LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=self.lr_warmup
            )

            # chain them
            lr_scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, main_scheduler],
                milestones=[self.lr_warmup] # handover at 'lr_warmup' epochs
            )
        else:
            lr_scheduler = main_scheduler

        lr_scheduler_config = {
            "scheduler": lr_scheduler,
            "interval": "step",
            "frequency": 1,
            "monitor": "val/loss"
        }

        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

    ### ADDITIONAL HELPER METHODS ###

    def _get_param_groups(self):
        """
        Separates parameters into groups for differential learning rates.
        Returns a list of dictionaries acceptable by PyTorch optimizers.
        """
        mult = getattr(self, 'capacity_lr_mult', 1.0)
        if mult != 1.0:
            if getattr(self.hparams, 'use_differential_lr', False):
                raise ValueError("capacity_lr_mult and use_differential_lr are not combined")
            from .components.chimp import Batched_2Additive_Choquet
            caps = [p for m in self.modules() if isinstance(m, Batched_2Additive_Choquet)
                    for p in m.parameters(recurse=False)]
            cap_ids = set(map(id, caps))
            rest = [p for p in self.parameters() if id(p) not in cap_ids]
            base_lr = self.optimizer_cfg.get('lr') if hasattr(self.optimizer_cfg, 'get') else None
            if base_lr is None:
                raise ValueError("capacity_lr_mult needs optimizer.lr in the config")
            print(f"--- capacity LR x{mult}: {len(caps)} Choquet capacity tensors at lr {base_lr * mult} ---")
            return [{'params': rest}, {'params': caps, 'lr': base_lr * mult}]
        if not getattr(self.hparams, 'use_differential_lr', False):
            return self.parameters()

        # Head Parameters (Fast LR)
        head_params = list(self.final_output_head.parameters())

        # Encoder Parameters (Slow LR)
        head_ids = set(map(id, head_params))
        encoder_params = [p for p in self.parameters() if id(p) not in head_ids]

        encoder_lr = getattr(self.hparams, 'encoder_lr', 1e-5)

        print(f"--- DLR Active: {len(head_params)} tensors in Head, {len(encoder_params)} tensors in Encoder (LR={encoder_lr}) ---")

        return [
            {'params': head_params},
            {'params': encoder_params, 'lr': encoder_lr}
        ]

# HELPER

# Source: The Annotated Transformer
def rate(step, model_size, factor, warmup):
    """
    we have to default the step to 1 for LambdaLR function
    to avoid zero raising to negative power.
    """
    if step == 0:
        step = 1
    return factor * (
        model_size ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5))
    )
