import torch
import torch.nn as nn
from typing import Any, Optional
from omegaconf import DictConfig
from hydra.utils import instantiate

from .transformer_base import BaseSmilesTransformer, _maybe_instantiate
from .components.attention import create_padding_mask

class SmilesViT(BaseSmilesTransformer):
    def __init__(self,
                 patch_size: int,
                 patch_embedding: Any,
                 use_cls_token: bool = True,
                 **kwargs):
        # pass all the shared kwargs up to the parent
        super().__init__(**kwargs)
        '''self.save_hyperparameters(
            ignore=[
                'positional_encoder',
                'smiles_embedding',
                'encoder_layer',
                'decoder_layer',
                'final_output_head',
                'tokenizer',
                'patch_embedding',
                #'pos_embedding'
            ],
            logger=False
        )'''
        self.save_hyperparameters(logger=False)

        self.patch_size = patch_size
        self.src_padding_mask = None
        self.use_cls_token = use_cls_token
        self.patch_embedding = _maybe_instantiate(patch_embedding)

        if use_cls_token:
            # Zeros init: CLS starts neutral; the encoder learns to populate it
            # via self-attention over the spectrum patches.
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.d_model))

        # PRE-NORM
        #self.final_norm = nn.LayerNorm(self.d_model)

    # forward is separated into its distinct components for testing versatility

    def encode(self, src_spectrum, formula: Optional[torch.Tensor] = None):
        # patch_embedding handles all windowing/reshaping; outputs [B, num_tokens, d_model]
        patch_embeddings = self.patch_embedding(src_spectrum)

        # absolute input PE (no-op under rope); [B, num_patches, d_model] in/out
        patch_embeddings = self.input_positional(patch_embeddings)

        pad_mask = None
        self._formula_pad_mask = None
        if formula is not None and self.formula_encoder and self.formula_embedding is not None:
            self._formula_pad_mask = formula == self.formula_embedding.embedding.padding_idx
            formula_tokens = self.formula_embedding(formula) # [B, F, d_model]
            patch_embeddings = torch.cat([formula_tokens, patch_embeddings], dim=1) # → [B, F + N_patches, d_model]
            if self.formula_mask_padding:  # token ids (not counts): mask the formula padding
                n_patch = patch_embeddings.size(1) - formula.size(1)
                pad_mask = torch.cat([formula == self.formula_embedding.embedding.padding_idx,
                                      formula.new_zeros(formula.size(0), n_patch, dtype=torch.bool)], dim=1)

        if self.use_cls_token:
            B = patch_embeddings.size(0)
            cls = self.cls_token.expand(B, -1, -1)              # [B, 1, d_model]
            patch_embeddings = torch.cat([cls, patch_embeddings], dim=1)  # [B, 1+P, d_model]
            if pad_mask is not None:
                pad_mask = torch.cat([pad_mask.new_zeros(B, 1), pad_mask], dim=1)

        memory = self.transformer_encoder(
            src=patch_embeddings,
            src_key_padding_mask=pad_mask # formula padding only; spectra are continuous
        )

        if self.use_cls_token: # DEFUNCT
            # Store CLS output for aux-head pooling in _shared_step.
            # Slice stays in the computation graph — gradients flow through it.
            # memory is [B, L_layers, 1+P, d_model] when the encoder returns all layers for fusion
            self._cls_output = memory[..., 0, :] if memory.dim() == 3 else memory[:, -1, 0, :]  # [B, d_model]
            memory = memory[..., 1:, :]           # [B, (L_layers,) P, d_model] — decoder sees clean patches
        else:
            self._cls_output = None
            
        if self.encoder_fusion:
            memory = self.encoder_fusion(memory)

        # formula tokens, if any, come first in the memory (read by the spectrum-only CoCa pool)
        n_formula = formula.size(1) if (formula is not None and self.formula_encoder
                                        and self.formula_embedding is not None) else 0
        self._n_memory_prefix = n_formula
        if self.evidence_choquet is not None:
            # band evidence from the spectrum patches only
            memory = torch.cat([memory, self.evidence_choquet(memory[:, n_formula:])], dim=1)

        return memory
    
    def decode(self, tgt_smiles, memory, formula: Optional[torch.Tensor] = None,
               past_key_values=None, use_cache=False):
        # Decode the target sequence
        tgt_embedded = self.smiles_embedding(tgt_smiles)

        # absolute input PE (no-op under rope)
        tgt_embedded = self.input_positional(tgt_embedded)

        if use_cache:
            # Bypass nn.TransformerDecoder to thread KV cache per layer.
            # tgt_smiles contains only the new token(s) when past_key_values is set.
            tgt = tgt_embedded
            new_past_kvs = []
            for i, layer in enumerate(self.transformer_decoder.layers):
                layer_past_kv = past_key_values[i] if past_key_values is not None else None
                tgt, new_layer_kv = layer(
                    tgt, memory,
                    memory_key_padding_mask=self._memory_pad_mask(memory),
                    past_key_values=layer_past_kv,
                    use_cache=True,
                )
                new_past_kvs.append(new_layer_kv)
            return self.final_output_head(tgt), None, new_past_kvs
        
        if (formula is not None and self.formula_decoder and not self.formula_encoder and self.formula_embedding is not None):
            formula_tokens = self.formula_embedding(formula) # [B, 10, d_model]
            memory = torch.cat([memory, formula_tokens], dim=1) # → [B, N_patches + 10, d_model]

        decoder_output = self.transformer_decoder(
            tgt=tgt_embedded,
            memory=memory,
            tgt_mask=None,
            memory_key_padding_mask=self._memory_pad_mask(memory)  # formula pads (formula_mask_memory)
        )

        # collect cross-attention weights stored by each decoder layer
        layer_weights = [l.last_attn_weights for l in self.transformer_decoder.layers
                         if hasattr(l, 'last_attn_weights')]
        valid = [w for w in layer_weights if w is not None]
        attn_weights = torch.stack(valid).mean(0) if valid else None
        # shape when not None: [batch, seq_len, num_patches]

        return self.final_output_head(decoder_output), attn_weights, decoder_output