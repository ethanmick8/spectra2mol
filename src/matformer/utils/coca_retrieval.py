"""CoCa-latent-space k-NN retrieval index for RAG inference."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from tqdm import tqdm

if TYPE_CHECKING:
    from matformer.models.transformer_base import BaseSmilesTransformer


class CocaRetrieverIndex:
    """Nearest-neighbour index over CoCa SMILES embeddings.

    Stores L2-normalised [N, coca_latent_dim] embeddings for a reference corpus
    and supports cosine-similarity retrieval keyed by a spectrum embedding.
    Pure numpy matmul — no FAISS dependency; adequate for corpora up to ~500 k compounds.
    """

    def __init__(self, embs: np.ndarray, smiles: list[str]) -> None:
        if embs.ndim != 2:
            raise ValueError(f"embs must be 2-D, got shape {embs.shape}")
        if len(embs) != len(smiles):
            raise ValueError("embs and smiles must have the same length")
        self.embs = embs.astype(np.float32)
        self.smiles = list(smiles)

    def __len__(self) -> int:
        return len(self.smiles)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        smiles_list: list[str],
        model: "BaseSmilesTransformer",
        batch_size: int = 256,
        device: str = "cpu",
        max_smiles_len: int = 100,
    ) -> "CocaRetrieverIndex":
        """Encode *smiles_list* through the model's CoCa unimodal path and build an index.

        Requires the model to have CoCa enabled (coca_unimodal_depth > 0).
        """
        if not model._coca_enabled:
            raise RuntimeError(
                "CocaRetrieverIndex.build() requires a model with CoCa enabled "
                "(coca_unimodal_depth > 0)."
            )

        model.eval()
        pad_id = getattr(model.tokenizer, "pad_token_id", 0)
        bos_id = getattr(model.tokenizer, "bos_token_id", 1)
        eos_id = getattr(model.tokenizer, "eos_token_id", 2)
        all_embs: list[np.ndarray] = []

        for i in tqdm(range(0, len(smiles_list), batch_size), desc="Building CoCa index"):
            batch = smiles_list[i : i + batch_size]
            all_ids: list[list[int]] = []
            for smi in batch:
                ids = list(model.tokenizer.encode(smi))
                if not ids or ids[0] != bos_id:
                    ids = [bos_id] + ids
                if ids[-1] != eos_id:
                    ids = ids + [eos_id]
                ids = ids[:max_smiles_len]
                all_ids.append(ids)

            max_len = max(len(ids) for ids in all_ids)
            tokens = torch.full(
                (len(all_ids), max_len), pad_id, dtype=torch.long, device=device
            )
            for j, ids in enumerate(all_ids):
                tokens[j, : len(ids)] = torch.tensor(
                    ids, dtype=torch.long, device=device
                )

            emb = model._coca_embed_smiles_only(tokens)  # [B, D] cpu float32
            all_embs.append(emb.numpy())

        embs = np.concatenate(all_embs, axis=0)
        return cls(embs, list(smiles_list))

    @classmethod
    def from_npz(cls, path: str | Path) -> "CocaRetrieverIndex":
        data = np.load(str(path), allow_pickle=True)
        return cls(data["embs"], list(data["smiles"]))

    def save_npz(self, path: str | Path) -> None:
        np.savez_compressed(str(path), embs=self.embs, smiles=np.array(self.smiles))

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, spectrum_emb: np.ndarray, k: int) -> list[list[str]]:
        """Return the top-k nearest SMILES for each query in *spectrum_emb*.

        Parameters
        ----------
        spectrum_emb : float32 array [B, D], should be L2-normalised
        k            : number of neighbours to return per query

        Returns
        -------
        list of B lists, each containing k SMILES strings (descending similarity)
        """
        k_capped = min(k, len(self.smiles))
        if k_capped == 0:
            return [[] for _ in range(len(spectrum_emb))]

        # cosine similarity = dot product (both sides are L2-normalised)
        sims = spectrum_emb @ self.embs.T  # [B, N]

        if k_capped < len(self.smiles):
            # argpartition is O(N) vs O(N log N) for argsort — fast for large corpora
            top_idx = np.argpartition(sims, -k_capped, axis=1)[:, -k_capped:]  # [B, k]
        else:
            top_idx = np.tile(np.arange(len(self.smiles)), (len(spectrum_emb), 1))

        result = []
        for b in range(len(spectrum_emb)):
            row = top_idx[b]
            order = np.argsort(-sims[b, row])  # sort within the pre-selected top-k
            result.append([self.smiles[j] for j in row[order]])
        return result
