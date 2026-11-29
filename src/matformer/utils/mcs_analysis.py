"""
Maximum Common Substructure (MCS) decomposition analysis for beam predictions.

For each test sample, computes the MCS between ground truth and each beam
prediction, then extracts and classifies the *residual* — atoms in the true
molecule that are not covered by the MCS of the best beam.

Residuals are classified into structural error categories and aggregated
across the test set to reveal systematic failure modes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

RDLogger.logger().setLevel(RDLogger.CRITICAL)

# ---------------------------------------------------------------------------
# Residual classification SMARTS — order matters: first match wins.
# More specific patterns must precede general ones.
# ---------------------------------------------------------------------------
_RESIDUAL_CLASSES: list[tuple[str, str]] = [
    # Nitrogen-containing
    ("Tertiary amine",     "[NX3]([#6])([#6])[#6]"),
    ("Secondary amine",    "[NX3;H1]([#6])[#6]"),
    ("Primary amine",      "[NX3;H2][#6]"),
    ("Amide",              "[CX3](=O)[NX3]"),
    ("Nitro",              "[NX3](=O)=O"),
    # Oxygen-containing
    ("Carboxylic acid",    "[CX3](=O)[OX2H1]"),
    ("Ester",              "[#6][CX3](=O)[OX2][#6]"),
    ("Ketone/Aldehyde",    "[CX3H0,CX3H1](=O)"),
    ("Alcohol/Hydroxyl",   "[OX2H]"),
    ("Ether",              "[OD2]([#6])[#6]"),
    # Sulfur
    ("Thiol/Sulfide",      "[#16]"),
    # Halogens
    ("Halogen",            "[F,Cl,Br,I]"),
    # Unsaturation
    ("Alkyne",             "[#6]#[#6]"),
    ("Alkene",             "[#6]=[#6]"),
    # Ring systems (detected separately via ring info, but SMARTS catches aromatics)
    ("Aromatic ring",      "[a]"),
]
_RESIDUAL_PATTERNS: list[tuple[str, Chem.Mol]] = [
    (name, Chem.MolFromSmarts(smarts)) for name, smarts in _RESIDUAL_CLASSES
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MCSResult:
    """MCS result for a single (target, prediction) pair."""
    target_smiles: str
    pred_smiles: str
    mcs_smarts: Optional[str]
    num_mcs_atoms: int
    num_target_heavy: int
    coverage: float                     # num_mcs_atoms / num_target_heavy
    residual_indices: list[int]         # atom indices in target mol NOT in MCS
    residual_labels: list[str]          # error-category labels for each residual component


@dataclass
class MCSAggregation:
    """Aggregated MCS statistics across the full test set."""
    per_sample: list[MCSResult]
    coverages: np.ndarray               # best-beam MCS coverage per sample
    residual_counts: Counter            # label -> total count across all samples
    residual_co_occurrence: Counter     # (label_a, label_b) -> count
    residual_per_sample: list[list[str]]  # per-sample list of residual labels


# ---------------------------------------------------------------------------
# Core MCS computation
# ---------------------------------------------------------------------------

def compute_mcs(
    target_smiles: str,
    pred_smiles: str,
    timeout: int = 2,
) -> MCSResult:
    """Compute MCS between target and a single prediction.

    Parameters
    ----------
    target_smiles, pred_smiles : str
        SMILES strings.
    timeout : int
        FindMCS timeout in seconds (per pair).

    Returns
    -------
    MCSResult
    """
    t_mol = Chem.MolFromSmiles(target_smiles)
    p_mol = Chem.MolFromSmiles(pred_smiles)
    num_target_heavy = t_mol.GetNumHeavyAtoms() if t_mol else 0

    if t_mol is None or p_mol is None or num_target_heavy == 0:
        return MCSResult(
            target_smiles=target_smiles,
            pred_smiles=pred_smiles,
            mcs_smarts=None,
            num_mcs_atoms=0,
            num_target_heavy=num_target_heavy,
            coverage=0.0,
            residual_indices=list(range(num_target_heavy)),
            residual_labels=["Invalid SMILES"],
        )

    mcs = rdFMCS.FindMCS(
        [t_mol, p_mol],
        timeout=timeout,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        matchValences=True,
        ringMatchesRingOnly=True,
    )

    if mcs.canceled or mcs.numAtoms == 0:
        return MCSResult(
            target_smiles=target_smiles,
            pred_smiles=pred_smiles,
            mcs_smarts=mcs.smartsString if not mcs.canceled else None,
            num_mcs_atoms=0,
            num_target_heavy=num_target_heavy,
            coverage=0.0,
            residual_indices=list(range(num_target_heavy)),
            residual_labels=_classify_residual(t_mol, list(range(num_target_heavy))),
        )

    # Map MCS back onto the target molecule
    mcs_mol = Chem.MolFromSmarts(mcs.smartsString)
    match = t_mol.GetSubstructMatch(mcs_mol) if mcs_mol else ()
    matched_set = set(match)
    residual_idx = [i for i in range(num_target_heavy) if i not in matched_set]

    coverage = len(matched_set) / num_target_heavy
    labels = _classify_residual(t_mol, residual_idx) if residual_idx else []

    return MCSResult(
        target_smiles=target_smiles,
        pred_smiles=pred_smiles,
        mcs_smarts=mcs.smartsString,
        num_mcs_atoms=len(matched_set),
        num_target_heavy=num_target_heavy,
        coverage=coverage,
        residual_indices=residual_idx,
        residual_labels=labels,
    )


# ---------------------------------------------------------------------------
# Best-beam selection + aggregation
# ---------------------------------------------------------------------------

def analyze_beams(
    results: list[dict],
    timeout: int = 2,
) -> MCSAggregation:
    """Run MCS analysis across the full test set.

    For each sample, finds the beam prediction with the highest MCS coverage,
    then extracts and classifies the residual.

    Parameters
    ----------
    results : list of dict
        Each dict must have ``"target"`` (str) and ``"preds"`` (list[str]).
    timeout : int
        Per-pair FindMCS timeout in seconds.

    Returns
    -------
    MCSAggregation
    """
    per_sample: list[MCSResult] = []
    coverages = []
    residual_counts: Counter = Counter()
    residual_co: Counter = Counter()
    residual_per_sample: list[list[str]] = []

    for entry in results:
        target = entry["target"]
        preds = entry["preds"]

        best = compute_mcs(target, preds[0], timeout=timeout)
        for p in preds[1:]:
            r = compute_mcs(target, p, timeout=timeout)
            if r.coverage > best.coverage:
                best = r

        per_sample.append(best)
        coverages.append(best.coverage)
        residual_counts.update(best.residual_labels)
        residual_per_sample.append(best.residual_labels)

        # Co-occurrence: pairs of residual labels within the same sample
        unique_labels = sorted(set(best.residual_labels))
        for i, a in enumerate(unique_labels):
            for b in unique_labels[i + 1:]:
                residual_co[(a, b)] += 1

    return MCSAggregation(
        per_sample=per_sample,
        coverages=np.array(coverages),
        residual_counts=residual_counts,
        residual_co_occurrence=residual_co,
        residual_per_sample=residual_per_sample,
    )


# ---------------------------------------------------------------------------
# Residual classification
# ---------------------------------------------------------------------------

def _classify_residual(mol: Chem.Mol, residual_indices: list[int]) -> list[str]:
    """Classify residual atoms into structural error categories.

    Decomposes the residual atom set into connected components (using the
    molecular graph), then labels each component by the most specific
    matching SMARTS pattern.  Components that match no pattern are labelled
    by their local topology (ring vs chain).

    Parameters
    ----------
    mol : Chem.Mol
        The full target molecule.
    residual_indices : list[int]
        Atom indices NOT covered by the MCS.

    Returns
    -------
    list[str]
        One label per connected component.
    """
    if not residual_indices:
        return []

    residual_set = set(residual_indices)
    ri = mol.GetRingInfo()

    # --- Find connected components among residual atoms ---
    components: list[set[int]] = []
    visited: set[int] = set()
    for seed in residual_indices:
        if seed in visited:
            continue
        comp: set[int] = set()
        stack = [seed]
        while stack:
            node = stack.pop()
            if node in visited or node not in residual_set:
                continue
            visited.add(node)
            comp.add(node)
            for nb in mol.GetAtomWithIdx(node).GetNeighbors():
                nb_idx = nb.GetIdx()
                if nb_idx in residual_set and nb_idx not in visited:
                    stack.append(nb_idx)
        if comp:
            components.append(comp)

    # --- Classify each component ---
    labels: list[str] = []
    for comp in components:
        label = _label_component(mol, comp, ri)
        labels.append(label)

    return labels


def _label_component(
    mol: Chem.Mol,
    comp: set[int],
    ri: Chem.RingInfo,
) -> str:
    """Assign a single error-category label to a connected component."""

    # Check SMARTS patterns (first match wins — list is ordered specific→general)
    for name, pattern in _RESIDUAL_PATTERNS:
        if pattern is None:
            continue
        for match in mol.GetSubstructMatches(pattern):
            if comp.intersection(match):
                return name

    # Fallback: ring-based classification
    any_in_ring = any(ri.NumAtomRings(idx) > 0 for idx in comp)
    if any_in_ring:
        # Determine ring sizes present in the component
        ring_sizes = set()
        for ring in ri.AtomRings():
            if comp.intersection(ring):
                ring_sizes.add(len(ring))
        if ring_sizes:
            sizes_str = ",".join(str(s) for s in sorted(ring_sizes))
            return f"Ring ({sizes_str}-membered)"
        return "Ring (unknown size)"

    # Pure aliphatic chain
    if len(comp) == 1:
        atom = mol.GetAtomWithIdx(next(iter(comp)))
        sym = atom.GetSymbol()
        return f"Single atom ({sym})"

    return f"Aliphatic chain (len={len(comp)})"
