"""
BRICS-based fragment accuracy metrics.

Uses RDKit's BRICS decomposition (Degen et al., ChemMedChem 2008) to break
molecules into retrosynthetically meaningful fragments defined by 16 bond-
environment rules.  Fragment sets are compared between ground-truth and
predicted SMILES to compute:

- Per-sample fragment recall / precision / F1
- Macro-averaged recall / precision / F1 across the test set
- Per-structural-category precision / recall / F1 — fragments are classified
  by the chemical nature of the fragment itself (aromatic ring, amide, etc.)
  rather than by the BRICS bond-environment number on the dummy atom.  A
  single fragment may belong to multiple categories (multi-label).
- Fragment-representation statistics: how often each unique BRICS fragment
  appears in the ground-truth set, useful as a proxy for test-set diversity.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS

RDLogger.logger().setLevel(RDLogger.CRITICAL)

# ---------------------------------------------------------------------------
# Structural-category definitions
# ---------------------------------------------------------------------------
# Internal keys and their human-readable display names.  Order here is the
# canonical display order in plots (most chemically general → specific).

BRICS_CATEGORY_DISPLAY: dict[str, str] = {
    "aromatic_ring":       "aromatic ring",
    "nitrogen_heterocycle":"nitrogen heterocycle",
    "amide_lactam":        "amide / lactam",
    "carbonyl_non_amide":  "carbonyl (non-amide)",
    "ether_ester":         "ether / ester linkage",
    "hydroxyl":            "hydroxyl / alcohol",
    "halogen_bearing":     "halogen-bearing",
    "aliphatic_chain":     "aliphatic chain (≥3 C)",
    "other":               "other",
}

BRICS_CATEGORY_ORDER: list[str] = list(BRICS_CATEGORY_DISPLAY.keys())

# Compiled SMARTS patterns for structural classification.
# Applied to the fragment mol after stripping numbered dummy labels.
# [#6,#0] matches either carbon (#6) or a dummy attachment atom (#0 = atomic
# number 0) so that ether/ester linkages are detected even when one or both
# ends of the O are BRICS attachment points rather than explicit carbons.
_STRUCT_SMARTS: dict[str, Chem.Mol] = {
    "nitrogen_heterocycle": Chem.MolFromSmarts("[n,N;R]"),
    "amide_lactam":         Chem.MolFromSmarts("[CX3](=O)[NX3,NX2]"),
    "ether_ester":          Chem.MolFromSmarts("[#6,#0][OX2;!H][#6,#0]"),
    "hydroxyl":             Chem.MolFromSmarts("[OX2H]"),
    "halogen_bearing":      Chem.MolFromSmarts("[F,Cl,Br,I]"),
}


def _strip_brics_labels(smiles: str) -> str:
    """Replace ``[n*]`` numbered dummy atoms with plain ``[*]``."""
    return re.sub(r'\[\d+\*\]', '[*]', smiles)


def classify_brics_fragment(frag_smiles: str) -> list[str]:
    """Return the list of structural category keys that apply to *frag_smiles*.

    Classification is based on the chemical structure of the fragment, not on
    the BRICS bond-environment numbers.  The ``[n*]`` labels are stripped
    before analysis so they do not interfere with substructure matching.

    Categories are non-exclusive: a fragment may belong to several (e.g. a
    pyridine ring is both ``"aromatic_ring"`` and ``"nitrogen_heterocycle"``).
    Returns ``["other"]`` when no other category matches.
    """
    clean = _strip_brics_labels(frag_smiles)
    mol = Chem.MolFromSmiles(clean)
    if mol is None:
        return ["other"]

    cats: list[str] = []

    # Non-dummy heavy atoms for structural checks
    heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 0]

    # Aromatic ring: any non-dummy atom is aromatic
    if any(a.GetIsAromatic() for a in heavy):
        cats.append("aromatic_ring")

    # Nitrogen heterocycle: any N (aromatic or not) in a ring
    if mol.HasSubstructMatch(_STRUCT_SMARTS["nitrogen_heterocycle"]):
        cats.append("nitrogen_heterocycle")

    # Amide / lactam: C(=O)-N
    has_amide = bool(mol.HasSubstructMatch(_STRUCT_SMARTS["amide_lactam"]))
    if has_amide:
        cats.append("amide_lactam")

    # Carbonyl non-amide: any C=O bond where the C is NOT also in an amide
    has_co = any(
        b.GetBondType() == Chem.BondType.DOUBLE
        and {mol.GetAtomWithIdx(b.GetBeginAtomIdx()).GetAtomicNum(),
             mol.GetAtomWithIdx(b.GetEndAtomIdx()).GetAtomicNum()} == {6, 8}
        for b in mol.GetBonds()
    )
    if has_co and not has_amide:
        cats.append("carbonyl_non_amide")

    # Ether / ester linkage: C-O-C (bridging, non-hydroxylic O)
    if mol.HasSubstructMatch(_STRUCT_SMARTS["ether_ester"]):
        cats.append("ether_ester")

    # Hydroxyl / alcohol: OH group
    if mol.HasSubstructMatch(_STRUCT_SMARTS["hydroxyl"]):
        cats.append("hydroxyl")

    # Halogen-bearing
    if mol.HasSubstructMatch(_STRUCT_SMARTS["halogen_bearing"]):
        cats.append("halogen_bearing")

    # Aliphatic chain ≥ 3 carbons: non-aromatic, non-ring C with no C=C or C#C.
    # Avoids relying on hybridization assignment, which can be unreliable when
    # dummy atoms are present in the fragment mol.
    def _is_sp3_chain_c(atom):
        if atom.GetAtomicNum() != 6 or atom.GetIsAromatic() or atom.IsInRing():
            return False
        return all(
            b.GetBondType() == Chem.BondType.SINGLE
            for b in atom.GetBonds()
        )

    if sum(1 for a in heavy if _is_sp3_chain_c(a)) >= 3:
        cats.append("aliphatic_chain")

    return cats if cats else ["other"]


# ---------------------------------------------------------------------------
# Fragment extraction
# ---------------------------------------------------------------------------

def _decompose_brics(smiles: str) -> set[str]:
    """Return the set of canonical BRICS fragment SMILES for *smiles*.

    Normalises each fragment by canonicalising its SMILES string.  Returns
    the empty set when the molecule cannot be parsed or BRICS finds no bonds
    to cut (the full molecule is returned as a single fragment in that case,
    and we still include it so that exact matches are credited).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()
    try:
        raw_frags = BRICS.BRICSDecompose(mol, returnMols=False, singlePass=False)
    except Exception:
        return set()

    result: set[str] = set()
    for f in raw_frags:
        m = Chem.MolFromSmiles(f)
        result.add(Chem.MolToSmiles(m) if m is not None else f)
    return result


_brics_cache: dict[str, set[str]] = {}


def _cached_brics(smiles: str) -> set[str]:
    if smiles not in _brics_cache:
        _brics_cache[smiles] = _decompose_brics(smiles)
    return _brics_cache[smiles]


# Fragment classification is deterministic; cache to avoid re-running SMARTS
# across many repeated fragments in a large test set.
_classify_cache: dict[str, list[str]] = {}


def _cached_classify(frag: str) -> list[str]:
    if frag not in _classify_cache:
        _classify_cache[frag] = classify_brics_fragment(frag)
    return _classify_cache[frag]


# ---------------------------------------------------------------------------
# Per-sample comparison
# ---------------------------------------------------------------------------

@dataclass
class BRICSComparison:
    """BRICS-level comparison for one (target, prediction) pair."""
    target_smiles: str
    pred_smiles: str
    gt_fragments:   set[str]
    pred_fragments: set[str]
    shared:  set[str]
    missing: set[str]
    extra:   set[str]
    recall:    float
    precision: float
    f1:        float


def compare_brics(target: str, pred: str) -> BRICSComparison:
    gt = _cached_brics(target)
    pr = _cached_brics(pred)

    shared  = gt & pr
    missing = gt - pr
    extra   = pr - gt

    recall    = len(shared) / len(gt) if gt else 1.0
    precision = len(shared) / len(pr) if pr else (1.0 if not gt else 0.0)
    f1 = (2 * recall * precision / (recall + precision)) if (recall + precision) > 0 else 0.0

    return BRICSComparison(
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
class BRICSAggregation:
    """Aggregated BRICS accuracy across the test set."""
    per_sample: list[BRICSComparison]
    mean_recall:    float
    mean_precision: float
    mean_f1:        float
    # Global fragment-level counters keyed by fragment SMILES string
    fragment_shared:  Counter
    fragment_missing: Counter
    fragment_extra:   Counter
    # Per structural category: display_name -> {precision, recall, f1, tp, fp, fn, n_gt}
    class_metrics: dict[str, dict]
    # Ground-truth fragment frequency across the whole test set (diversity proxy)
    fragment_gt_freq: Counter


def analyze_brics_accuracy(results: list[dict]) -> BRICSAggregation:
    """Compute BRICS fragment accuracy across all test samples.

    Best beam is selected by recall then F1, matching the strategy used in
    :func:`~matformer.utils.fragment_accuracy.analyze_fragment_accuracy`.

    Per-category metrics are multi-label: each fragment contributes TP / FP /
    FN to every structural category it belongs to.  A fragment may therefore
    appear in several category totals simultaneously.

    Parameters
    ----------
    results : list of dict
        Each dict has ``"target"`` (str) and ``"preds"`` (list[str]).
    """
    _brics_cache.clear()
    _classify_cache.clear()

    per_sample: list[BRICSComparison] = []
    shared_counter:  Counter = Counter()
    missing_counter: Counter = Counter()
    extra_counter:   Counter = Counter()
    gt_freq_counter: Counter = Counter()

    for entry in results:
        target = entry["target"]
        preds  = entry["preds"]

        best = compare_brics(target, preds[0])
        for p in preds[1:]:
            c = compare_brics(target, p)
            if (c.recall, c.f1) > (best.recall, best.f1):
                best = c

        per_sample.append(best)
        shared_counter.update(best.shared)
        missing_counter.update(best.missing)
        extra_counter.update(best.extra)
        gt_freq_counter.update(best.gt_fragments)

    recalls    = [c.recall    for c in per_sample]
    precisions = [c.precision for c in per_sample]
    f1s        = [c.f1        for c in per_sample]

    # Per-structural-category TP / FP / FN (multi-label)
    class_tp: Counter = Counter()
    class_fp: Counter = Counter()
    class_fn: Counter = Counter()

    for comp in per_sample:
        for frag in comp.shared:
            for cat in _cached_classify(frag):
                class_tp[cat] += 1
        for frag in comp.missing:
            for cat in _cached_classify(frag):
                class_fn[cat] += 1
        for frag in comp.extra:
            for cat in _cached_classify(frag):
                class_fp[cat] += 1

    all_cats = set(class_tp) | set(class_fp) | set(class_fn)
    class_metrics: dict[str, dict] = {}
    for cat in all_cats:
        tp = class_tp.get(cat, 0)
        fp = class_fp.get(cat, 0)
        fn = class_fn.get(cat, 0)
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f  = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        display = BRICS_CATEGORY_DISPLAY.get(cat, cat)
        class_metrics[display] = {
            "precision": p, "recall": r, "f1": f,
            "tp": tp, "fp": fp, "fn": fn,
            "n_gt": tp + fn,
        }

    _brics_cache.clear()
    _classify_cache.clear()

    return BRICSAggregation(
        per_sample=per_sample,
        mean_recall=float(np.mean(recalls))       if recalls else 0.0,
        mean_precision=float(np.mean(precisions)) if precisions else 0.0,
        mean_f1=float(np.mean(f1s))               if f1s else 0.0,
        fragment_shared=shared_counter,
        fragment_missing=missing_counter,
        fragment_extra=extra_counter,
        class_metrics=class_metrics,
        fragment_gt_freq=gt_freq_counter,
    )


def brics_class_metrics_to_df(agg: BRICSAggregation) -> pd.DataFrame:
    """Convert per-category metrics to a tidy DataFrame suitable for W&B tables."""
    rows = []
    for cat, m in agg.class_metrics.items():
        rows.append({
            "Category":  cat,
            "Precision": round(m["precision"], 4),
            "Recall":    round(m["recall"],    4),
            "F1":        round(m["f1"],        4),
            "TP":    m["tp"],
            "FP":    m["fp"],
            "FN":    m["fn"],
            "N_GT":  m["n_gt"],
        })
    return pd.DataFrame(rows).sort_values("F1", ascending=True).reset_index(drop=True)
