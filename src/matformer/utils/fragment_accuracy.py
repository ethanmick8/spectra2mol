"""
Fragment-level accuracy metrics (Tanimoto-free).

Decomposes both the ground truth and predicted SMILES into structural
fragments using the existing fragmentation engine in ``smiles_analysis``,
then compares fragment sets via set operations:

- **Fragment recall**  = |shared| / |GT fragments|
- **Fragment precision** = |shared| / |predicted fragments|
- **Fragment F1**       = harmonic mean of recall and precision

These are computed per-sample (best beam) and aggregated.  Additionally,
per-fragment miss/shared/extra counters are accumulated so that downstream
visualisation code (e.g. ``plot_fragment_images_with_percentage_file``) can
consume them directly.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from matformer.utils.smiles_analysis import _derive_fragment_df

RDLogger.logger().setLevel(RDLogger.CRITICAL)


# ---------------------------------------------------------------------------
# Fragment extraction — thin wrapper around _derive_fragment_df
# ---------------------------------------------------------------------------

def _extract_fragments(smiles: str) -> set[tuple[str, str]]:
    """Return the set of (canonical_fragment_smiles, label) for a SMILES.

    Uses the existing fragmentation engine.  Returns an empty set if the
    molecule cannot be parsed or fragmented.
    """
    try:
        df = _derive_fragment_df([smiles])
    except Exception:
        return set()

    if df is None or df.empty:
        return set()

    frags: set[tuple[str, str]] = set()
    for _, row in df.iterrows():
        frags.add((row["fragment_smiles"], row["fragment_label"]))
    return frags


# Cache to avoid re-fragmenting the same SMILES repeatedly across beams
_frag_cache: dict[str, set[tuple[str, str]]] = {}


def _cached_fragments(smiles: str) -> set[tuple[str, str]]:
    if smiles not in _frag_cache:
        _frag_cache[smiles] = _extract_fragments(smiles)
    return _frag_cache[smiles]


# ---------------------------------------------------------------------------
# Per-sample comparison
# ---------------------------------------------------------------------------

@dataclass
class FragmentComparison:
    """Fragment-level comparison for one (target, prediction) pair."""
    target_smiles: str
    pred_smiles: str
    gt_fragments: set[tuple[str, str]]
    pred_fragments: set[tuple[str, str]]
    shared: set[tuple[str, str]]
    missing: set[tuple[str, str]]     # in GT but not pred
    extra: set[tuple[str, str]]       # in pred but not GT
    recall: float
    precision: float
    f1: float


def compare_fragments(target: str, pred: str) -> FragmentComparison:
    """Compare fragment sets between a target and prediction."""
    gt = _cached_fragments(target)
    pr = _cached_fragments(pred)

    shared = gt & pr
    missing = gt - pr
    extra = pr - gt

    recall = len(shared) / len(gt) if gt else 1.0
    precision = len(shared) / len(pr) if pr else (1.0 if not gt else 0.0)
    f1 = (2 * recall * precision / (recall + precision)) if (recall + precision) > 0 else 0.0

    return FragmentComparison(
        target_smiles=target,
        pred_smiles=pred,
        gt_fragments=gt,
        pred_fragments=pr,
        shared=shared,
        missing=missing,
        extra=extra,
        recall=recall,
        precision=precision,
        f1=f1,
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

@dataclass
class FragmentAggregation:
    """Aggregated fragment accuracy across the test set."""
    per_sample: list[FragmentComparison]
    mean_recall: float
    mean_precision: float
    mean_f1: float
    # Per-fragment counters (keyed by (smiles, label) tuple)
    fragment_shared: Counter
    fragment_missing: Counter
    fragment_extra: Counter
    # Per-beam count deltas: beam_idx (0-based) → list of (pred_count − gt_count)
    per_beam_count_deltas: dict = None  # type: ignore[assignment]
    # Per-beam sample categories: beam_idx → list of str
    # ('perfect' | 'hallucinated_only' | 'missing_only' | 'both')
    per_beam_categories: dict = None  # type: ignore[assignment]


def analyze_fragment_accuracy(
    results: list[dict],
) -> FragmentAggregation:
    """Compute fragment-level accuracy across all test samples.

    For each sample, selects the beam prediction with the highest fragment
    recall (ties broken by F1).

    Parameters
    ----------
    results : list of dict
        Each dict has ``"target"`` (str) and ``"preds"`` (list[str]).

    Returns
    -------
    FragmentAggregation
    """
    _frag_cache.clear()

    per_sample: list[FragmentComparison] = []
    shared_counter: Counter = Counter()
    missing_counter: Counter = Counter()
    extra_counter: Counter = Counter()

    per_beam_count_deltas: defaultdict = defaultdict(list)
    per_beam_categories:   defaultdict = defaultdict(list)

    for entry in results:
        target = entry["target"]
        preds  = entry["preds"]

        # Compare every beam so we can record per-beam data in one pass,
        # then pick the best by recall → F1 (identical selection logic as before).
        beam_comparisons = [compare_fragments(target, p) for p in preds]
        best = max(beam_comparisons, key=lambda c: (c.recall, c.f1))

        per_sample.append(best)
        shared_counter.update(best.shared)
        missing_counter.update(best.missing)
        extra_counter.update(best.extra)

        gt_count = len(best.gt_fragments)  # same value for every beam of this sample
        for k, c in enumerate(beam_comparisons):
            per_beam_count_deltas[k].append(len(c.pred_fragments) - gt_count)
            has_m = bool(c.missing)
            has_e = bool(c.extra)
            if   not has_m and not has_e: cat = "perfect"
            elif not has_m:               cat = "hallucinated_only"
            elif not has_e:               cat = "missing_only"
            else:                         cat = "both"
            per_beam_categories[k].append(cat)

    recalls    = [c.recall    for c in per_sample]
    precisions = [c.precision for c in per_sample]
    f1s        = [c.f1        for c in per_sample]

    _frag_cache.clear()

    return FragmentAggregation(
        per_sample=per_sample,
        mean_recall=float(np.mean(recalls))       if recalls else 0.0,
        mean_precision=float(np.mean(precisions)) if precisions else 0.0,
        mean_f1=float(np.mean(f1s))               if f1s else 0.0,
        fragment_shared=shared_counter,
        fragment_missing=missing_counter,
        fragment_extra=extra_counter,
        per_beam_count_deltas=dict(per_beam_count_deltas),
        per_beam_categories=dict(per_beam_categories),
    )


def aggregation_to_results_df(agg: FragmentAggregation):
    """Convert aggregation to a DataFrame compatible with
    ``plot_fragment_images_with_percentage_file`` functions.

    Returns a DataFrame with columns:
        GT_SMILES, Pred_SMILES, GT_Fragments, Pred_Fragments,
        Shared_Fragments, Missing_Fragments, Extra_Fragments,
        Fragment_Recall, Fragment_Precision, Fragment_F1
    """
    import pandas as pd

    rows = []
    for c in agg.per_sample:
        rows.append({
            "GT_SMILES": c.target_smiles,
            "Pred_SMILES": c.pred_smiles,
            "GT_Fragments": list(c.gt_fragments),
            "Pred_Fragments": list(c.pred_fragments),
            "Shared_Fragments": list(c.shared),
            "Missing_Fragments": list(c.missing),
            "Extra_Fragments": list(c.extra),
            "Fragment_Recall": c.recall,
            "Fragment_Precision": c.precision,
            "Fragment_F1": c.f1,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fragment difficulty analysis
# ---------------------------------------------------------------------------

def _fragment_descriptors(smiles: str) -> dict | None:
    """Compute chemical descriptors for a fragment SMILES.

    Dummy atoms (*) are replaced with methyl groups so RDKit can compute
    descriptors on a valid molecule.
    """
    # Replace attachment points with methyl for descriptor computation
    capped = smiles.replace("*", "[CH3]")
    mol = Chem.MolFromSmiles(capped)
    if mol is None:
        # Fallback: try the raw SMILES
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    n_heavy = mol.GetNumHeavyAtoms()
    n_hetero = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6))
    n_ring_atoms = sum(1 for a in mol.GetAtoms() if a.IsInRing())
    n_aromatic = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    n_rot = Descriptors.NumRotatableBonds(mol)

    # Count distinct ring sizes
    ri = mol.GetRingInfo()
    ring_sizes = set(len(r) for r in ri.AtomRings()) if ri.NumRings() > 0 else set()

    # Degree of unsaturation
    mol_h = Chem.AddHs(mol)
    cnt: dict[int, int] = {}
    for atom in mol_h.GetAtoms():
        n = atom.GetAtomicNum()
        cnt[n] = cnt.get(n, 0) + 1
    C = cnt.get(6, 0); N = cnt.get(7, 0); H = cnt.get(1, 0)
    X = cnt.get(9, 0) + cnt.get(17, 0) + cnt.get(35, 0) + cnt.get(53, 0)
    dou = (2 * C + 2 + N - H - X) / 2.0

    # Number of attachment points in the original fragment
    n_attach = smiles.count("*")

    return {
        "n_heavy": n_heavy,
        "n_hetero": n_hetero,
        "hetero_ratio": n_hetero / n_heavy if n_heavy > 0 else 0.0,
        "n_ring_atoms": n_ring_atoms,
        "n_aromatic": n_aromatic,
        "n_rotatable": n_rot,
        "n_rings": ri.NumRings(),
        "ring_sizes": ring_sizes,
        "dou": dou,
        "n_attachments": n_attach,
    }


def analyze_fragment_difficulty(
    agg: FragmentAggregation,
    min_total: int = 10,
    frequency_percentile: float = 50.0,
) -> pd.DataFrame:
    """Identify chemically difficult fragments among well-represented ones.

    Filters to fragments appearing at least ``min_total`` times AND above
    ``frequency_percentile`` in total occurrence count, then annotates each
    with structural descriptors and miss rate.

    Parameters
    ----------
    agg : FragmentAggregation
        Output of :func:`analyze_fragment_accuracy`.
    min_total : int
        Minimum total occurrences (shared + missed) to consider.
    frequency_percentile : float
        Only include fragments above this percentile in total count,
        controlling for rarity.

    Returns
    -------
    pd.DataFrame
        One row per fragment with columns: fragment_smiles, label,
        shared, missed, total, miss_rate, plus all descriptor columns,
        plus ``context_diversity`` (number of distinct parent molecules
        the fragment appeared in), and ``difficulty_rank`` (1 = hardest).
    """
    all_frags = set(agg.fragment_shared) | set(agg.fragment_missing)
    if not all_frags:
        return pd.DataFrame()

    rows = []
    for frag in all_frags:
        smi, lbl = frag
        shared = agg.fragment_shared.get(frag, 0)
        missed = agg.fragment_missing.get(frag, 0)
        total = shared + missed
        if total < min_total:
            continue
        rows.append({
            "fragment_smiles": smi,
            "label": lbl,
            "shared": shared,
            "missed": missed,
            "total": total,
            "miss_rate": missed / total,
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Filter to top frequency_percentile
    threshold = np.percentile(df["total"], 100.0 - frequency_percentile)
    df = df[df["total"] >= threshold].copy()

    if df.empty:
        return df

    # Compute chemical descriptors
    desc_rows = []
    for _, row in df.iterrows():
        desc = _fragment_descriptors(row["fragment_smiles"])
        desc_rows.append(desc if desc is not None else {})
    desc_df = pd.DataFrame(desc_rows, index=df.index)
    df = pd.concat([df, desc_df], axis=1)

    # Context diversity: count distinct parent molecules containing each fragment
    context_counts = {}
    for comp in agg.per_sample:
        for frag in comp.gt_fragments:
            if frag not in context_counts:
                context_counts[frag] = set()
            context_counts[frag].add(comp.target_smiles)

    df["context_diversity"] = df.apply(
        lambda r: len(context_counts.get((r["fragment_smiles"], r["label"]), set())),
        axis=1,
    )

    # Difficulty rank: sort by miss rate descending among frequent fragments
    df = df.sort_values("miss_rate", ascending=False).reset_index(drop=True)
    df["difficulty_rank"] = range(1, len(df) + 1)

    return df
