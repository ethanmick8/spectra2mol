"""
Murcko scaffold accuracy analysis.

Extracts Murcko scaffolds (Murcko & Waldman, JACS 1996) from both ground-
truth and predicted SMILES and evaluates:

- Top-k scaffold accuracy: fraction of samples where the scaffold of any of
  the top-k beam predictions matches the scaffold of the target.
- Generic scaffold accuracy: same, but using carbon-skeleton scaffolds where
  all heteroatoms and bond orders are normalised to C-C single bonds.
- Scaffold diversity of the test set: number of unique scaffolds, frequency
  distribution, and fraction of acyclic molecules with no scaffold.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.logger().setLevel(RDLogger.CRITICAL)


# ---------------------------------------------------------------------------
# Scaffold extraction helpers
# ---------------------------------------------------------------------------

def _murcko_scaffold(smiles: str) -> str | None:
    """Return the canonical Murcko scaffold SMILES, or None for acyclics."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
    except Exception:
        return None
    if scaf is None or scaf.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(scaf)


def _generic_scaffold(smiles: str) -> str | None:
    """Return the canonical generic (carbon-skeleton) Murcko scaffold, or None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            return None
        gen = MurckoScaffold.MakeScaffoldGeneric(scaf)
    except Exception:
        return None
    if gen is None or gen.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(gen)


_murcko_cache:  dict[str, str | None] = {}
_generic_cache: dict[str, str | None] = {}


def _cached_murcko(smiles: str) -> str | None:
    if smiles not in _murcko_cache:
        _murcko_cache[smiles] = _murcko_scaffold(smiles)
    return _murcko_cache[smiles]


def _cached_generic(smiles: str) -> str | None:
    if smiles not in _generic_cache:
        _generic_cache[smiles] = _generic_scaffold(smiles)
    return _generic_cache[smiles]


# ---------------------------------------------------------------------------
# Results dataclass
# ---------------------------------------------------------------------------

@dataclass
class ScaffoldResults:
    """Scaffold-level accuracy and diversity for the test set."""
    # Top-k accuracy (k -> fraction of samples scaffold-matched within top-k)
    topk_murcko_acc:  dict[int, float]
    topk_generic_acc: dict[int, float]
    # Per-sample scaffold strings for the target and the top-1 prediction
    target_scaffolds:      list[str | None]
    top1_pred_scaffolds:   list[str | None]
    # Per-sample top-1 Murcko scaffold match flag
    scaffold_match_top1:   list[bool]
    # Dataset diversity
    n_unique_murcko:    int
    n_unique_generic:   int
    scaffold_freq:      Counter    # murcko scaffold SMILES -> count in test set
    acyclic_fraction:   float      # fraction of targets with no Murcko scaffold


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------

def analyze_scaffold_accuracy(
    results: list[dict],
    ks: list[int] = [1, 5, 10, 20],
) -> ScaffoldResults:
    """Compute scaffold accuracy and diversity metrics across test samples.

    Parameters
    ----------
    results : list of dict
        Each dict has ``"target"`` (str) and ``"preds"`` (list[str]).
    ks : list of int
        Top-k thresholds; values exceeding the actual beam width are ignored.
    """
    _murcko_cache.clear()
    _generic_cache.clear()

    if not results:
        return ScaffoldResults(
            topk_murcko_acc={}, topk_generic_acc={},
            target_scaffolds=[], top1_pred_scaffolds=[],
            scaffold_match_top1=[], n_unique_murcko=0, n_unique_generic=0,
            scaffold_freq=Counter(), acyclic_fraction=0.0,
        )

    beam_cap  = max(len(r["preds"]) for r in results)
    valid_ks  = [k for k in ks if k <= beam_cap]

    scaffold_hits: dict[int, int] = {k: 0 for k in valid_ks}
    generic_hits:  dict[int, int] = {k: 0 for k in valid_ks}

    target_scaffolds:    list[str | None] = []
    top1_pred_scaffolds: list[str | None] = []
    scaffold_match_top1: list[bool]       = []
    scaffold_freq:   Counter = Counter()
    generic_scaf_set: set[str] = set()
    acyclic_count = 0

    for entry in results:
        target = entry["target"]
        preds  = entry["preds"]

        t_murcko  = _cached_murcko(target)
        t_generic = _cached_generic(target)

        target_scaffolds.append(t_murcko)
        top1_pred_scaffolds.append(_cached_murcko(preds[0]))
        scaffold_match_top1.append(
            t_murcko is not None and t_murcko == _cached_murcko(preds[0])
        )

        if t_murcko:
            scaffold_freq[t_murcko] += 1
        else:
            acyclic_count += 1
        if t_generic:
            generic_scaf_set.add(t_generic)

        for k in valid_ks:
            pred_murcko  = {_cached_murcko(p)  for p in preds[:k]}
            pred_generic = {_cached_generic(p) for p in preds[:k]}
            if t_murcko  is not None and t_murcko  in pred_murcko:
                scaffold_hits[k] += 1
            if t_generic is not None and t_generic in pred_generic:
                generic_hits[k]  += 1

    n = len(results)
    _murcko_cache.clear()
    _generic_cache.clear()

    return ScaffoldResults(
        topk_murcko_acc={k: scaffold_hits[k] / n for k in valid_ks},
        topk_generic_acc={k: generic_hits[k] / n  for k in valid_ks},
        target_scaffolds=target_scaffolds,
        top1_pred_scaffolds=top1_pred_scaffolds,
        scaffold_match_top1=scaffold_match_top1,
        n_unique_murcko=len(scaffold_freq),
        n_unique_generic=len(generic_scaf_set),
        scaffold_freq=scaffold_freq,
        acyclic_fraction=acyclic_count / n,
    )
