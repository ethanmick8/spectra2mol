import random
from typing import Dict, List, Optional, Tuple
import torch


class FormulaIsomerIndex:
    """
    Maps molecular formula strings to all co-formula molecules seen in the
    training set.  At lookup time, the querying molecule is excluded so that
    the returned tensors represent constitutional isomers (same formula,
    different connectivity) rather than the target itself.

    Usage
    -----
    index = FormulaIsomerIndex(max_isomers=8)
    index.build(train_formulas, train_smiles_strs, train_tokenized)
    isomers = index.get_isomers("C2H6O", exclude_smiles="CCO")
    # -> list of up to 8 torch.LongTensors (other molecules with formula C2H6O)
    """

    def __init__(self, max_isomers: int = 8):
        self.max_isomers = max_isomers
        # formula -> [(canonical_smiles_str, tokenized_tensor), ...]
        self._index: Dict[str, List[Tuple[str, torch.Tensor]]] = {}

    def build(
        self,
        formulas: List[str],
        smiles_strs: List[str],
        tokenized_smiles: List[torch.Tensor],
    ) -> None:
        """
        Populate the index from parallel lists of formula strings, raw SMILES
        strings, and pre-tokenized tensors.  All three lists must be the same
        length.  Duplicate (formula, smiles) pairs are de-duplicated so that
        the same molecule is stored at most once per formula bucket.
        """
        self._index = {}
        seen: set = set()  # (formula, smiles_str) pairs already stored
        for formula, smi, tok in zip(formulas, smiles_strs, tokenized_smiles):
            key = (formula, smi)
            if key in seen:
                continue
            seen.add(key)
            if formula not in self._index:
                self._index[formula] = []
            self._index[formula].append((smi, tok))

    def get_isomers(
        self,
        formula: str,
        exclude_smiles: str,
        rng: Optional[random.Random] = None,
    ) -> List[torch.Tensor]:
        """
        Return up to ``max_isomers`` tokenized tensors for molecules that share
        ``formula`` but whose canonical SMILES differs from ``exclude_smiles``.

        Parameters
        ----------
        formula : str
            Molecular formula key (e.g. "C2H6O").
        exclude_smiles : str
            The canonical SMILES of the query molecule; excluded from results.
        rng : random.Random, optional
            A seeded RNG instance for reproducible sampling.  Falls back to
            the module-level ``random`` if not provided.

        Returns
        -------
        list of torch.LongTensor
            Variable-length list (0 … max_isomers) of 1-D token ID tensors.
        """
        bucket = self._index.get(formula, [])
        candidates = [tok for smi, tok in bucket if smi != exclude_smiles]
        if not candidates:
            return []
        if len(candidates) > self.max_isomers:
            sampler = rng if rng is not None else random
            candidates = sampler.sample(candidates, self.max_isomers)
        return candidates

    def __len__(self) -> int:
        return len(self._index)

    def stats(self) -> Dict[str, int]:
        """Return {formula: number_of_stored_molecules} for inspection."""
        return {f: len(v) for f, v in self._index.items()}

    def multi_formula_counts(self) -> int:
        """Number of formulas that have more than one molecule (true isomer groups)."""
        return sum(1 for v in self._index.values() if len(v) > 1)
