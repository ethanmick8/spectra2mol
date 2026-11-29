"""Rejection sampling: filter beam predictions by molecular formula match."""

from typing import List

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


def reject_by_formula(
    all_preds: List[List[str]],
    targets: List[str],
) -> List[List[str]]:
    """Filter beam predictions to keep only those matching the target's molecular formula.

    For each sample, computes the target's formula via RDKit and retains only
    predictions whose formula matches.  Non-matching predictions are dropped
    (the list may shrink).

    Args:
        all_preds: List of length N, each element is a list of K predicted SMILES.
        targets: List of N target SMILES strings.

    Returns:
        Filtered predictions (same outer length N, inner lengths <= K).
    """
    filtered = []
    for preds, target in zip(all_preds, targets):
        target_mol = Chem.MolFromSmiles(target)
        if target_mol is None:
            filtered.append(preds)
            continue
        target_formula = rdMolDescriptors.CalcMolFormula(target_mol)

        matching = []
        for pred_smiles in preds:
            pred_mol = Chem.MolFromSmiles(pred_smiles)
            if pred_mol is None:
                continue
            if rdMolDescriptors.CalcMolFormula(pred_mol) == target_formula:
                matching.append(pred_smiles)

        filtered.append(matching if matching else preds)

    return filtered


def topk_accuracy_from_filtered(
    filtered_preds: List[List[str]],
    targets: List[str],
    ks: List[int],
) -> dict:
    """Compute Top-k accuracy from (possibly filtered) prediction lists.

    Args:
        filtered_preds: List of N prediction lists (variable length after filtering).
        targets: List of N target SMILES.
        ks: List of k values to compute accuracy for.

    Returns:
        Dict mapping ``f"Top_{k}_rejected"`` to accuracy float.
    """
    counts = {k: 0 for k in ks}
    total = len(targets)
    for preds, target in zip(filtered_preds, targets):
        for k in ks:
            if target in preds[:k]:
                counts[k] += 1
    return {f"Top_{k}_rejected": counts[k] / total if total > 0 else 0.0 for k in ks}
