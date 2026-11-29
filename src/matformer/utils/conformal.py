"""
utility functions for rank-based split conformal prediction.
"""

import math
import numpy as np
from rdkit import Chem


# Priority-ordered (most specific/rare first) SMARTS patterns for FG stratification
_FG_PATTERNS = [
    ("nitro",    "[N+](=O)[O-]"),
    ("halogen",  "[F,Cl,Br,I]"),
    ("amine",    "[NX3;H2,H1,H0;!$(NC=O)]"),
    ("carbonyl", "[CX3]=[OX1]"),
    ("alcohol",  "[OX2H]"),
    ("aromatic", "c1ccccc1"),
]


def canonical(smi: str) -> str | None:
    """Return the RDKit canonical SMILES, or None if the SMILES is invalid."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def rank_score(true_smi: str, pred_list: list[str]) -> int:
    """
    1-indexed rank of the true canonical SMILES in the beam.

    Returns ``len(pred_list) + 1`` if the true molecule is not found in the
    beam (worst non-conformity score).
    """
    true_can = canonical(true_smi)
    if true_can is None:
        return len(pred_list) + 1

    for rank, pred in enumerate(pred_list, start=1):
        pred_can = canonical(pred)
        if pred_can is not None and pred_can == true_can:
            return rank

    return len(pred_list) + 1


def compute_qhat(ranks: np.ndarray, alpha: float) -> float:
    """
    Compute the CP quantile q_hat from an array of non-conformity scores.

    Uses the finite-sample-valid formula:
        q_hat = quantile(ranks, ceil((1-alpha)(n+1)/n))

    Parameters
    ----------
    ranks : 1-D integer array of non-conformity scores (rank_score values).
    alpha : desired miscoverage level (e.g. 0.1 for 90% coverage).

    Returns
    -------
    float q_hat — the smallest prediction-set size guaranteeing (1-alpha) coverage.
    """
    n = len(ranks)
    if n == 0:
        return np.inf
    quantile_level = min(math.ceil((1 - alpha) * (n + 1)) / n, 1.0)
    return float(np.quantile(ranks, quantile_level))


def get_fg_class(smi: str) -> str:
    """
    Assign a molecule to a single functional-group stratum.

    Priority: nitro > halogen > amine > carbonyl > alcohol > aromatic > other.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return "other"

    for label, smarts in _FG_PATTERNS:
        pat = Chem.MolFromSmarts(smarts)
        if pat is not None and mol.HasSubstructMatch(pat):
            return label

    return "other"


def mondrian_qhat(
    ranks: np.ndarray,
    labels: list[str],
    alpha: float,
    min_stratum_size: int = 30,
) -> dict[str, float]:
    """
    Compute per-stratum q_hat values (Mondrian conformal prediction).

    Strata with fewer than ``min_stratum_size`` calibration samples are skipped
    (callers should fall back to the global q_hat for those strata).

    Parameters
    ----------
    ranks  : 1-D array of rank scores (same length as labels).
    labels : list of stratum labels (one per calibration sample).
    alpha  : desired miscoverage level.
    min_stratum_size : minimum number of cal samples required per stratum.

    Returns
    -------
    dict mapping stratum label → q_hat float.
    """
    ranks = np.asarray(ranks)
    labels = np.asarray(labels)
    result: dict[str, float] = {}

    for stratum in np.unique(labels):
        mask = labels == stratum
        stratum_ranks = ranks[mask]
        if len(stratum_ranks) < min_stratum_size:
            continue
        result[stratum] = compute_qhat(stratum_ranks, alpha)

    return result


def empirical_coverage(ranks: np.ndarray, q_hat: float) -> float:
    """Fraction of samples whose rank_score <= q_hat (i.e., true answer in prediction set)."""
    ranks = np.asarray(ranks)
    if len(ranks) == 0:
        return 0.0
    return float(np.mean(ranks <= q_hat))
