import math
import re
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import rdkit.Chem as Chem
from typing import Dict, List, Optional
import seaborn as sns
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, AllChem, DataStructs, Descriptors
from rdkit.Chem import rdRascalMCES

# ---------------------------------------------------------------------------
# Functional group regex patterns for SMILES strings.
# These are intentionally conservative — each pattern is unambiguous in
# standard SMILES notation. More complex groups (e.g. tertiary amine) are
# omitted here because regex cannot distinguish them reliably without
# full SMARTS substructure matching.
# Key caveat: patterns operate on the raw predicted SMILES string, so they
# may miss equivalent representations (e.g. canonical vs non-canonical).
# ---------------------------------------------------------------------------
_FG_SMILES_REGEX = {
    # Halogens — single atoms or fixed 2-char sequences, very reliable
    'Fluorine':         [r'F'],
    'Chlorine':         [r'Cl'],
    'Bromine':          [r'Br'],
    'Iodine':           [r'I'],
    # Triple bonds — unambiguous notation
    'Cyano':            [r'C#N', r'N#C'],
    'Alkyne':           [r'C#C'],
    # Double bonds
    'Alkene':           [r'[Cc]=[Cc]'],
    # Nitrogen-carbonyl (most specific first to avoid subset collisions)
    'Amide':            [r'C\(=O\)N', r'NC\(=O\)'],
    # Oxygen-carbonyl (ester before carboxylic acid — ester requires atom after O)
    'Ester':            [r'C\(=O\)O[A-Za-z\[]'],
    'Carboxylic Acid':  [r'C\(=O\)O(?![A-Za-z\[])'],
    'Ketone':           [r'[Cc]\(=O\)[Cc]'],
    'Aldehyde':         [r'\[CH\]=O', r'O=\[CH\]'],
    # Heteroatom functional groups
    'Alcohol':          [r'\[OH\]'],
    'Primary Amine':    [r'\[NH2\]'],
    'Secondary Amine':  [r'\[NH\]'],
    'Sulfide':          [r'[Cc]S[Cc]'],
}


def _map_fg_positions(smiles: str) -> dict:
    """
    Return character-index sets for each functional group present in ``smiles``.

    Uses ``_FG_SMILES_REGEX`` regex patterns. Each matched span contributes
    all of its character indices, so overlapping groups share positions.
    Used as a fallback when RDKit cannot parse the SMILES.

    Returns
    -------
    dict[str, list[int]]
        Mapping from group name to sorted list of SMILES character indices.
        Groups with no match are absent.
    """
    result = {}
    for fg_name, patterns in _FG_SMILES_REGEX.items():
        positions: set[int] = set()
        for pattern in patterns:
            for m in re.finditer(pattern, smiles):
                positions.update(range(m.start(), m.end()))
        if positions:
            result[fg_name] = sorted(positions)
    return result


# ---------------------------------------------------------------------------
# Shared SMARTS patterns — used by both the attention map and the
# functional-group performance figure, compiled once at import time.
# ---------------------------------------------------------------------------
_FG_SMARTS: dict[str, str] = {
    'Tertiary Amine':   '[NX3]([#6])([#6])[#6]',
    'Secondary Amine':  '[NX3;H1]([#6])[#6]',
    'Primary Amine':    '[NX3;H2][#6]',
    'Amide':            '[C](=[O])[N]',
    'Sulfide':          '[#16X2H0]([#6])[#6]',
    'Cyano':            '[CX1]#[N]',
    'Alkene':           '[#6]=[#6]',
    'Alkyne':           '[#6]#[#6]',
    'Chlorine':         '[Cl]',
    'Fluorine':         '[F]',
    'Bromine':          '[Br]',
    'Iodine':           '[I]',
    'Ester':            '[#6][C](=[O])[O][#6]',
    'Benzene':          'c1ccccc1',
    'Ketone':           '[#6][C](=[O])[#6]',
    'Alcohol':          '[#6][OX2H]',
    'Carboxylic Acid':  '[CX3](=O)[OX2H1]',
    'Ether':            '[OD2]([#6])[#6]',
    'Aldehyde':         '[CX3H1](=O)[#6]',
}
_FG_PATTERNS: dict[str, Chem.Mol] = {
    name: Chem.MolFromSmarts(smarts) for name, smarts in _FG_SMARTS.items()
}

# ---------------------------------------------------------------------------
# RDKit-based SMILES → character-position mapping
# ---------------------------------------------------------------------------

# Only Cl and Br appear as two-character atoms outside of brackets in standard
# organic SMILES.  All other elements in the "organic subset" are one character
# (B C N O P S F I) or are written with explicit brackets ([Na], [Mg], …).
_TWO_CHAR_SMILES_ATOMS: frozenset = frozenset({'Cl', 'Br'})
# Non-bracketed aromatic symbols recognised by RDKit
_AROMATIC_SMILES_ATOMS: frozenset = frozenset('bcnosp')


def _smiles_atom_spans(smiles: str) -> dict[int, tuple[int, int]]:
    """
    Walk ``smiles`` left-to-right and return the character span of each atom.

    Atom indices match RDKit's ordering for the same string: atoms are numbered
    in the order of their *first appearance* (left to right), which is exactly
    how ``Chem.MolFromSmiles`` assigns them.

    Handles:
    - Bracketed atoms: ``[NH2]``, ``[C@@H]``, ``[13C]``, ``[O-]``
    - Two-character elements: ``Cl``, ``Br``
    - Single-character elements: ``C N O S P F I B``
    - Aromatic atoms (non-bracketed): ``c n o s p b``
    - Ring closures (digits and ``%dd``), bonds, branches, dots: skipped

    Returns
    -------
    dict[int, tuple[int, int]]
        ``{atom_idx: (start, end)}`` with end exclusive (Python slice style).
    """
    spans: dict[int, tuple[int, int]] = {}
    atom_idx = 0
    i = 0
    n = len(smiles)

    while i < n:
        c = smiles[i]

        if c == '[':                                        # bracketed atom
            start = i
            i += 1
            while i < n and smiles[i] != ']':
                i += 1
            i += 1                                          # consume ']'
            spans[atom_idx] = (start, i)
            atom_idx += 1

        elif c.isupper():                                   # non-bracketed heavy atom
            start = i
            if i + 1 < n and smiles[i:i + 2] in _TWO_CHAR_SMILES_ATOMS:
                i += 2                                      # e.g. Cl, Br
            else:
                i += 1                                      # e.g. C N O S P F I B
            spans[atom_idx] = (start, i)
            atom_idx += 1

        elif c in _AROMATIC_SMILES_ATOMS:                  # aromatic atom
            spans[atom_idx] = (i, i + 1)
            atom_idx += 1
            i += 1

        elif c == '%':                                      # ring-closure %dd
            i += 3

        else:                                               # bond / branch / digit / dot
            i += 1

    return spans


def _rdkit_fg_positions(smiles: str) -> dict[str, list[int]]:
    """
    Map each functional group to its character positions in ``smiles`` using
    RDKit substructure matching.

    Unlike the regex fallback, this correctly handles all SMILES
    representations of a group (aromatic, non-canonical, etc.) because it
    works on the parsed molecule rather than the raw string.

    Algorithm
    ---------
    1. Parse ``smiles`` → RDKit ``Mol`` (returns regex fallback on failure).
    2. Build ``atom_idx → char_span`` via :func:`_smiles_atom_spans`.
    3. For each group in ``_FG_PATTERNS``, call ``GetSubstructMatches``
       and collect the union of character spans for all matched atom sets.

    Returns
    -------
    dict[str, list[int]]
        ``{group_name: sorted_char_indices}``; absent when no match.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:                                         # invalid SMILES → regex fallback
        return _map_fg_positions(smiles)

    atom_spans = _smiles_atom_spans(smiles)
    result: dict[str, list[int]] = {}

    for fg_name, pattern in _FG_PATTERNS.items():
        if pattern is None:
            continue
        matches = mol.GetSubstructMatches(pattern)
        if not matches:
            continue

        char_positions: set[int] = set()
        for match in matches:
            for atom_idx in match:
                span = atom_spans.get(atom_idx)
                if span is not None:
                    char_positions.update(range(span[0], span[1]))

        if char_positions:
            result[fg_name] = sorted(char_positions)

    return result

def create_attention_heatmap(
    attn: np.ndarray,
    target: str,
    pred: str,
) -> "Figure":
    """
    Plots a cross-attention heatmap for a single generated molecule.

    Parameters
    ----------
    attn : np.ndarray, shape [seq_len, num_patches]
        Attention weights averaged over decoder layers and heads.
    target : str
        Ground-truth SMILES (used in title).
    pred : str
        Top-1 predicted SMILES (used for y-axis labels and title).
    """
    # Trim padding rows: keep up to the first all-zero row (EOS position)
    nonzero_rows = np.any(attn > 0, axis=1)
    last_row = int(np.argmin(nonzero_rows)) if not nonzero_rows.all() else attn.shape[0]
    last_row = max(last_row, 1)
    attn = attn[:last_row]

    # y-axis: individual characters from the predicted SMILES (truncated to match rows)
    chars = list(pred[:last_row]) if len(pred) >= last_row else list(pred) + [""] * (last_row - len(pred))

    is_match = target == pred
    title = f"{'MATCH' if is_match else 'NO MATCH'}  |  pred: {pred[:40]}{'...' if len(pred) > 40 else ''}"

    fig, ax = plt.subplots(figsize=(max(6, attn.shape[1] // 8), max(4, last_row // 3)))
    sns.heatmap(
        attn,
        ax=ax,
        cmap="viridis",
        vmin=0.0,
        xticklabels=False,
        yticklabels=chars,
        cbar_kws={"shrink": 0.6},
    )
    ax.set_xlabel("Spectrum Patch Index")
    ax.set_ylabel("Generated Token")
    ax.set_title(title, fontsize=9)
    plt.tight_layout()
    return fig


def create_fg_attention_map(
    attn: np.ndarray,
    target_smiles: str,
    pred_smiles: str,
    patch_size: int,
    gradcam: Optional[np.ndarray] = None,
    spectra: Optional[np.ndarray] = None,
    wavenumbers: Optional[np.ndarray] = None,
) -> Optional["Figure"]:
    """
    Plot cross-attention aggregated by functional group against full-spectrum resolution.

    Regex identifies which token positions in ``pred_smiles`` correspond to each
    functional group, averages their attention rows into a per-group attention
    profile ``[num_patches]``, then upsamples to full spectrum resolution
    ``[spectra_len]``.

    Within-patch distribution (sub-patch resolution):
        - If ``gradcam`` is provided, each patch's total attention weight is
          distributed across its raw spectrum points proportionally to the
          GradCAM magnitude at those points. This achieves sub-patch
          resolution (important when patch_size is large, e.g. 75).
        - Without ``gradcam``, attention is spread uniformly within each patch.

    Parameters
    ----------
    attn : np.ndarray, shape [seq_len, num_patches]
        Cross-attention weights (layer-averaged, head-averaged).
    pred_smiles : str
        Top-1 predicted SMILES (token-level character positions are indexed here).
    patch_size : int
        Number of raw spectrum points per encoder patch.
    gradcam : np.ndarray, optional, shape [spectra_len]
        Gradient-magnitude attribution map (|grad| from a backward pass on
        total attention w.r.t. the raw spectrum). Used for sub-patch weighting.
    wavenumbers : np.ndarray, optional, shape [spectra_len]
        Actual wavenumber values for the x-axis. Uses point indices if absent.

    Returns
    -------
    Figure or None
        None if no functional groups are found in ``pred_smiles``.
    """
    is_match = target_smiles == pred_smiles
    #if not is_match:
    #    return None
    
    fg_positions = _rdkit_fg_positions(pred_smiles)
    if not fg_positions:
        return None

    seq_len, num_patches = attn.shape
    spectra_len = num_patches * patch_size  # accurate when evenly divisible

    # --- Per-functional-group attention profile: [num_fg, num_patches] ---
    fg_names = list(fg_positions.keys())
    fg_attn = np.zeros((len(fg_names), num_patches))
    for i, name in enumerate(fg_names):
        valid_pos = [p for p in fg_positions[name] if p < seq_len]
        if valid_pos:
            fg_attn[i] = attn[valid_pos].mean(axis=0)

    # --- Upsample to full spectrum: [num_fg, spectra_len] ---
    full_res = np.zeros((len(fg_names), spectra_len))
    for p in range(num_patches):
        start = p * patch_size
        end = min(start + patch_size, spectra_len)
        actual_len = end - start

        if gradcam is not None and gradcam.size >= end:
            # Sub-patch weighting: distribute patch attention by GradCAM magnitude
            within = np.abs(gradcam[start:end]).astype(float)
            total = within.sum()
            within = within / total if total > 0 else np.ones(actual_len) / actual_len
        else:
            within = np.ones(actual_len) / actual_len  # uniform fallback

        # fg_attn[:, p] is [num_fg]; within is [actual_len]
        full_res[:, start:end] = fg_attn[:, p:p+1] * within[np.newaxis, :]

    # --- Plot ---
    x = wavenumbers if wavenumbers is not None else np.arange(spectra_len)
    x_label = 'Wavenumber (cm⁻¹)' if wavenumbers is not None else 'Spectrum Point Index'
    title = (
        f'Functional Group Attention  |  {"MATCH" if is_match else "NO MATCH"} | '
        f'PRED: {pred_smiles[:60]}{"..." if len(pred_smiles) > 60 else ""} | '
        f'TRUE: {target_smiles[:60]}{"..." if len(pred_smiles) > 60 else ""}'
    )

    fig, ax = plt.subplots(figsize=(14, max(3, len(fg_names) * 0.55 + 1.5)))
    im = ax.imshow(
        full_res,
        aspect='auto',
        cmap='hot_r',
        extent=[float(x[0]), float(x[-1]), len(fg_names) - 0.5, -0.5],
        interpolation='nearest',
        vmin=0.0,
    )
    ax.set_yticks(range(len(fg_names)))
    ax.set_yticklabels(fg_names, fontsize=9)
    ax.set_xlabel(x_label)
    ax.set_title(title, fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.5, label='Attention weight (arb.)')

    if spectra is not None:
        if len(spectra) == 1625:
            spec_x = np.linspace(650, 3900, num=1625, dtype=int)
        else:
            spec_x = wavenumbers if wavenumbers is not None else np.arange(len(spectra))
        ax2 = ax.twinx()
        # modify spectra to depict % transmittance
        spectra_transm = (1.0 - spectra) * 100.0
        ax2.plot(spec_x, spectra_transm, color='steelblue', linewidth=1.0, alpha=0.65)
        ax2.set_ylabel('% Transmission', color='steelblue', fontsize=9)
        ax2.tick_params(axis='y', labelcolor='steelblue', labelsize=8)
        ax2.set_ylim(bottom=0)

    plt.tight_layout()
    return fig


def create_aggregate_fg_attention_map(
    results: list,
    patch_size: int,
    wavenumbers: Optional[np.ndarray] = None,
) -> Optional["Figure"]:
    """
    Compute mean functional-group attention profiles across all correct
    (exact-match) predictions and visualise as a single heatmap.

    For every correct prediction that has stored attention weights the
    function:

    1. Identifies functional groups present in the predicted SMILES via
       RDKit substructure matching (``_rdkit_fg_positions``).
    2. Averages the attention rows that correspond to each group into a
       per-group, patch-resolution profile.
    3. Upsamples to full spectrum resolution — GradCAM-weighted when
       ``entry["gradcam"]`` is available, otherwise uniform within each
       patch.

    The full-resolution profiles are then averaged across all samples that
    contain each functional group, yielding one row per group in the output
    heatmap.  Y-axis labels include the per-group sample count so the
    statistical weight of each row is immediately visible.

    Parameters
    ----------
    results : list of dict
        Entries from ``TestSmilesLogger.results``.  Each entry must contain
        ``"target"``, ``"preds"`` (list of str), ``"attn_weights"``
        (numpy array or torch tensor of shape ``[seq_len, num_patches]``, or
        ``None``), and optionally ``"gradcam"`` (numpy array of shape
        ``[spectra_len]``, or ``None``).
    patch_size : int
        Number of raw spectrum points per encoder patch.
    wavenumbers : np.ndarray, optional
        Wavenumber values for the x-axis.  Uses point indices if absent.

    Returns
    -------
    Figure or None
        ``None`` if no correct predictions with stored attention weights are
        found, or if none of those predictions contain any recognised
        functional groups.
    """
    from collections import defaultdict

    fg_accumulator: dict[str, list[np.ndarray]] = defaultdict(list)
    n_correct_with_attn = 0

    for entry in results:
        if entry["attn_weights"] is None:
            continue
        pred_smiles = entry["preds"][0]
        if pred_smiles != entry["target"]:
            continue

        n_correct_with_attn += 1
        attn = entry["attn_weights"]
        if hasattr(attn, "numpy"):
            attn = attn.numpy()

        gradcam = entry.get("gradcam")
        seq_len, num_patches = attn.shape
        cur_spectra_len = num_patches * patch_size

        fg_positions = _rdkit_fg_positions(pred_smiles)
        if not fg_positions:
            continue

        for fg_name, positions in fg_positions.items():
            valid_pos = [p for p in positions if p < seq_len]
            if not valid_pos:
                continue
            fg_patch_attn = attn[valid_pos].mean(axis=0)  # [num_patches]

            # Upsample to full spectrum resolution
            full_res = np.zeros(cur_spectra_len)
            for p in range(num_patches):
                start = p * patch_size
                end = min(start + patch_size, cur_spectra_len)
                actual_len = end - start

                if gradcam is not None and gradcam.size >= end:
                    within = np.abs(gradcam[start:end]).astype(float)
                    total = within.sum()
                    within = within / total if total > 0 else np.ones(actual_len) / actual_len
                else:
                    within = np.ones(actual_len) / actual_len

                full_res[start:end] = fg_patch_attn[p] * within

            fg_accumulator[fg_name].append(full_res)

    if not fg_accumulator:
        return None

    # Sort groups by descending sample count so the most-observed are on top
    fg_names = sorted(fg_accumulator.keys(), key=lambda n: -len(fg_accumulator[n]))
    avg_profiles = np.stack(
        [np.mean(fg_accumulator[name], axis=0) for name in fg_names]
    )  # [num_fg, spectra_len]

    #NOTE # Per-row normalisation: divide each FG profile by its own maximum so that
    # every row spans [0, 1].  This makes the plot a map of *where* each group
    # attends rather than *how intensely*, enabling consistent visual comparison
    # across groups regardless of token-count differences.  The tradeoff is that
    # absolute attention sharpness (concentration vs. diffuseness) between groups
    # is no longer directly readable from colour alone. #NOTE 
    row_maxes = avg_profiles.max(axis=1, keepdims=True)
    row_maxes = np.where(row_maxes > 0, row_maxes, 1.0)  # guard zero rows
    avg_profiles = avg_profiles / row_maxes

    count_labels = [f"{name}  (n={len(fg_accumulator[name])})" for name in fg_names]
    x = wavenumbers if wavenumbers is not None else np.arange(avg_profiles.shape[1])
    x_label = 'Wavenumber (cm⁻¹)' if wavenumbers is not None else 'Spectrum Point Index'

    fig, ax = plt.subplots(figsize=(14, max(3, len(fg_names) * 0.55 + 2.0)))
    im = ax.imshow(
        avg_profiles,
        aspect='auto',
        cmap='hot_r',
        extent=[float(x[0]), float(x[-1]), len(fg_names) - 0.5, -0.5],
        interpolation='nearest',
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_yticks(range(len(fg_names)))
    ax.set_yticklabels(count_labels, fontsize=9)
    ax.set_xlabel(x_label)
    ax.set_title(
        f'Aggregate Functional-Group Attention  |  '
        f'{n_correct_with_attn} correct predictions with stored weights',
        fontsize=10,
    )
    plt.colorbar(im, ax=ax, shrink=0.5, label='Normalised mean attention')
    plt.tight_layout()
    return fig


def create_brics_accuracy_figure(agg) -> Optional["Figure"]:
    """Multi-panel summary of BRICS fragment accuracy.

    Panel layout (2 rows × 2 cols):
      [0,0] Per-sample recall / precision / F1 histograms
      [0,1] Per-BRICS-class F1 / Recall / Precision grouped bar chart
      [1,0] Top 20 most frequently missed BRICS fragments
      [1,1] Ground-truth fragment frequency distribution (diversity proxy)

    Parameters
    ----------
    agg : brics_analysis.BRICSAggregation
    """
    if not agg.per_sample:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(18, 13))

    # --- [0,0] Recall / Precision / F1 distributions ---
    ax = axes[0, 0]
    recalls    = [c.recall    for c in agg.per_sample]
    precisions = [c.precision for c in agg.per_sample]
    f1s        = [c.f1        for c in agg.per_sample]
    bins = np.linspace(0, 1, 30)
    ax.hist(recalls,    bins=bins, alpha=0.5, label=f"Recall (μ={agg.mean_recall:.3f})",       color="steelblue")
    ax.hist(precisions, bins=bins, alpha=0.5, label=f"Precision (μ={agg.mean_precision:.3f})", color="coral")
    ax.hist(f1s,        bins=bins, alpha=0.5, label=f"F1 (μ={agg.mean_f1:.3f})",               color="seagreen")
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.set_title("BRICS Fragment Recall / Precision / F1 Distribution")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # --- [0,1] Per-structural-category grouped bar chart ---
    # Sort by F1 ascending so the hardest categories sit at the top.
    ax = axes[0, 1]
    if agg.class_metrics:
        cm      = agg.class_metrics
        classes = sorted(cm.keys(), key=lambda c: cm[c]["f1"])
        y       = np.arange(len(classes))
        width   = 0.25
        ax.barh(y - width, [cm[c]["recall"]    for c in classes], width, label="Recall",    color="steelblue", alpha=0.8)
        ax.barh(y,         [cm[c]["precision"] for c in classes], width, label="Precision", color="coral",     alpha=0.8)
        ax.barh(y + width, [cm[c]["f1"]        for c in classes], width, label="F1",        color="seagreen",  alpha=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{c}  (n={cm[c]['n_gt']})" for c in classes], fontsize=9)
        ax.set_xlabel("Score")
        ax.set_xlim(0, 1.05)
        ax.legend(fontsize=9)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        macro_f1 = float(np.mean([cm[c]["f1"] for c in cm]))
        ax.axvline(macro_f1, color="black", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_title(f"Per-Category Metrics  (macro F1={macro_f1:.3f})")
    else:
        ax.text(0.5, 0.5, "No class data", transform=ax.transAxes, ha="center", va="center")
        ax.set_title("Per-Category Metrics")

    # --- [1,0] Top missed BRICS fragments ---
    ax = axes[1, 0]
    if agg.fragment_missing:
        items  = agg.fragment_missing.most_common(20)
        labels = [f"{smi[:32]}{'…' if len(smi) > 32 else ''}" for smi, _ in items]
        counts = [c for _, c in items]
        y_pos  = np.arange(len(labels))
        ax.barh(y_pos, counts, color="indianred", edgecolor="white", alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Times missed")
        ax.set_title("Top 20 Most Frequently Missed BRICS Fragments")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No missed fragments", transform=ax.transAxes,
                ha="center", va="center", fontsize=12)
        ax.set_title("Missed BRICS Fragments")

    # --- [1,1] Fragment frequency distribution (diversity proxy) ---
    ax = axes[1, 1]
    if agg.fragment_gt_freq:
        freq_values  = list(agg.fragment_gt_freq.values())
        n_unique     = len(freq_values)
        singleton_rt = sum(1 for v in freq_values if v == 1) / n_unique
        ax.hist(freq_values, bins=min(50, max(10, n_unique // 5)),
                color="mediumpurple", edgecolor="white", alpha=0.85, log=True)
        ax.set_xlabel("Fragment occurrence count in GT test set")
        ax.set_ylabel("Number of distinct fragments (log scale)")
        ax.set_title(
            f"BRICS Fragment Frequency Distribution\n"
            f"{n_unique} unique fragments  |  singleton rate: {singleton_rt:.1%}"
        )
        ax.grid(axis="y", linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No frequency data", transform=ax.transAxes,
                ha="center", va="center")
        ax.set_title("Fragment Frequency Distribution")

    fig.suptitle(
        f"BRICS Fragment Accuracy  |  N={len(agg.per_sample)}  |  "
        f"Recall={agg.mean_recall:.3f}  Precision={agg.mean_precision:.3f}  "
        f"F1={agg.mean_f1:.3f}",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    return fig


def create_scaffold_accuracy_figure(scaffold_res) -> Optional["Figure"]:
    """Multi-panel summary of scaffold-level accuracy and test-set diversity.

    Panel layout (2 rows × 2 cols):
      [0,0] Top-k accuracy bar chart: Murcko vs generic scaffolds
      [0,1] Scaffold frequency distribution (how often each scaffold recurs)
      [1,0] Top-1 scaffold match rate vs scaffold frequency scatter
      [1,1] Top 10 most frequent scaffolds bar chart

    Parameters
    ----------
    scaffold_res : scaffold_analysis.ScaffoldResults
    """
    from collections import Counter as _Counter

    if not scaffold_res.target_scaffolds:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # --- [0,0] Top-k accuracy grouped bars ---
    ax = axes[0, 0]
    ks = sorted(scaffold_res.topk_murcko_acc.keys())
    if ks:
        x   = np.arange(len(ks))
        wid = 0.35
        mv  = [scaffold_res.topk_murcko_acc[k]  for k in ks]
        gv  = [scaffold_res.topk_generic_acc[k] for k in ks]
        ax.bar(x - wid / 2, mv, wid, label="Murcko scaffold",  color="steelblue", alpha=0.85)
        ax.bar(x + wid / 2, gv, wid, label="Generic scaffold", color="coral",     alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Top-{k}" for k in ks])
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Accuracy")
        ax.legend(fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        for i, (m, g) in enumerate(zip(mv, gv)):
            ax.text(i - wid / 2, m + 0.015, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
            ax.text(i + wid / 2, g + 0.015, f"{g:.3f}", ha="center", va="bottom", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No accuracy data", transform=ax.transAxes, ha="center", va="center")
    ax.set_title("Top-k Scaffold Accuracy  (Murcko vs Generic)")

    # --- [0,1] Scaffold frequency distribution ---
    ax = axes[0, 1]
    if scaffold_res.scaffold_freq:
        freq_vals = list(scaffold_res.scaffold_freq.values())
        n_unique  = len(freq_vals)
        n_total   = sum(freq_vals)
        ax.hist(freq_vals, bins=min(40, max(10, n_unique // 3)),
                color="teal", edgecolor="white", alpha=0.85, log=True)
        ax.set_xlabel("Times scaffold appears in test set")
        ax.set_ylabel("Number of distinct scaffolds (log scale)")
        ax.set_title(
            f"Scaffold Frequency Distribution\n"
            f"{n_unique} unique Murcko scaffolds across {n_total} cyclic molecules"
        )
        ax.grid(axis="y", linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "All targets are acyclic\n(no Murcko scaffolds)",
                transform=ax.transAxes, ha="center", va="center", fontsize=11)
        ax.set_title("Scaffold Frequency Distribution")

    # --- [1,0] Match rate vs frequency scatter ---
    ax = axes[1, 0]
    scaf_total = _Counter()
    scaf_match = _Counter()
    for scaf, matched in zip(scaffold_res.target_scaffolds, scaffold_res.scaffold_match_top1):
        if scaf is not None:
            scaf_total[scaf] += 1
            if matched:
                scaf_match[scaf] += 1

    if scaf_total:
        freqs       = [scaf_total[s]                         for s in scaf_total]
        match_rates = [scaf_match.get(s, 0) / scaf_total[s] for s in scaf_total]
        ax.scatter(freqs, match_rates, alpha=0.5, s=20, color="steelblue")
        ax.axhline(0.5, color="red", linestyle="--", linewidth=1, alpha=0.7, label="50% match rate")
        ax.set_xscale("log")
        ax.set_xlabel("Scaffold frequency in test set (log)")
        ax.set_ylabel("Top-1 scaffold match rate")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No scaffold match data", transform=ax.transAxes,
                ha="center", va="center")
    ax.set_title("Top-1 Scaffold Match Rate vs Frequency")

    # --- [1,1] Top 10 most frequent scaffolds ---
    ax = axes[1, 1]
    if scaffold_res.scaffold_freq:
        top10  = scaffold_res.scaffold_freq.most_common(10)
        labels = [
            f"{smi[:28]}{'…' if len(smi) > 28 else ''}  (n={cnt})"
            for smi, cnt in top10
        ]
        counts = [cnt for _, cnt in top10]
        y_pos  = np.arange(len(labels))
        ax.barh(y_pos, counts, color="teal", edgecolor="white", alpha=0.85)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Occurrences in test set")
        ax.set_title("Top 10 Most Frequent Scaffolds")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No scaffold data", transform=ax.transAxes,
                ha="center", va="center")
        ax.set_title("Top 10 Most Frequent Scaffolds")

    n            = len(scaffold_res.target_scaffolds)
    murcko_top1  = scaffold_res.topk_murcko_acc.get(1, float("nan"))
    generic_top1 = scaffold_res.topk_generic_acc.get(1, float("nan"))
    fig.suptitle(
        f"Scaffold Analysis  |  N={n}  |  "
        f"Murcko Top-1={murcko_top1:.3f}  Generic Top-1={generic_top1:.3f}  |  "
        f"{scaffold_res.n_unique_murcko} unique scaffolds  |  "
        f"acyclic={scaffold_res.acyclic_fraction:.1%}",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    return fig


# ===========================================================================
# Case Study Figure
# ===========================================================================

def _tanimoto_sim(s1: str, s2: str) -> float:
    m1, m2 = Chem.MolFromSmiles(s1), Chem.MolFromSmiles(s2)
    if m1 is None or m2 is None:
        return 0.0
    fp1 = AllChem.GetMorganFingerprintAsBitVect(m1, 2, 2048)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(m2, 2, 2048)
    return float(DataStructs.TanimotoSimilarity(fp1, fp2))


def _draw_mol_to_ax(ax, smiles: str, title: str = "", size=(280, 200)) -> None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        img = Draw.MolToImage(mol, size=size)
        ax.imshow(np.array(img))
    else:
        ax.set_facecolor("#fff0f0")
        ax.text(0.5, 0.5, "Invalid\nSMILES", ha="center", va="center",
                transform=ax.transAxes, fontsize=9, color="darkred")
    ax.axis("off")
    short = (smiles[:30] + "…") if len(smiles) > 30 else smiles
    ax.set_title(f"{title}\n{short}", fontsize=6.5, pad=3)


def _select_case_study_entries(results: list) -> dict:
    """
    Return {'success': entry, 'near_miss': entry, 'failure': entry}.

    success   — top-1 is an exact canonical match.
    near_miss — top-1 wrong, but either the correct SMILES appears somewhere
                in the beam (rank > 1) OR best-beam Tanimoto >= 0.5.
                Beam-found near-misses are preferred over tanimoto-only ones.
    failure   — correct SMILES never appears in any beam AND best-beam
                Tanimoto < 0.25.
    """
    def _can(s):
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m) if m is not None else None

    selected = {"success": None, "near_miss": None, "failure": None}
    tan_near_miss = None  # fallback near-miss: tanimoto-based only, no beam hit

    for entry in results:
        target_can = _can(entry["target"]) or entry["target"]
        preds = entry["preds"]
        pred0_can = _can(preds[0]) or preds[0]

        if pred0_can == target_can:
            if selected["success"] is None:
                selected["success"] = entry
        else:
            any_beam_match = any((_can(p) or p) == target_can for p in preds[1:])
            best_tan = max(_tanimoto_sim(entry["target"], p) for p in preds)

            if selected["near_miss"] is None and any_beam_match:
                selected["near_miss"] = entry
            elif tan_near_miss is None and not any_beam_match and best_tan >= 0.5:
                tan_near_miss = entry

            if selected["failure"] is None and not any_beam_match and best_tan < 0.25:
                selected["failure"] = entry

        if all(v is not None for v in selected.values()):
            break

    if selected["near_miss"] is None and tan_near_miss is not None:
        selected["near_miss"] = tan_near_miss

    return selected


def _beam_rank(target: str, preds: list) -> Optional[int]:
    """1-based position of the first correct prediction, or None."""
    m = Chem.MolFromSmiles(target)
    t_can = Chem.MolToSmiles(m) if m is not None else target
    for i, p in enumerate(preds):
        pm = Chem.MolFromSmiles(p)
        if pm is not None and Chem.MolToSmiles(pm) == t_can:
            return i + 1
    return None


def _select_multiple_case_study_sets(results: list, n: int = 3) -> list:
    """
    Return up to ``n`` non-overlapping {success, near_miss, failure} dicts
    by running ``_select_case_study_entries`` repeatedly, each time excluding
    entries already claimed by a previous set.
    """
    used_ids: set = set()
    sets: list = []
    for _ in range(n):
        remaining = [e for e in results if id(e) not in used_ids]
        if not remaining:
            break
        cases = _select_case_study_entries(remaining)
        if not any(v is not None for v in cases.values()):
            break
        for v in cases.values():
            if v is not None:
                used_ids.add(id(v))
        sets.append(cases)
    return sets


def create_case_study_figure(
    cases: dict,
    patch_size: int,
    wavenumbers: Optional[np.ndarray] = None,
) -> Optional["Figure"]:
    """
    Render one case-study figure given a pre-selected ``cases`` dict
    (keys: ``'success'``, ``'near_miss'``, ``'failure'``; values: result
    entries or ``None``).

    Each column:
      Row 0 — ground-truth molecule (left) and top-1 predicted mol (right),
               with SMILES subtitle and Tanimoto score.
      Row 1 — attention heatmap (``hot_r`` imshow, mean over all decoder
               tokens) with the absorbance spectrum overlaid on a twin
               right-side y-axis.  GradCAM sub-patch weighting is applied
               when available.  A compact horizontal colorbar is inset at
               the upper-left of the spectrum panel.
    """
    from matplotlib.gridspec import GridSpec
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes as _inset_axes

    if not any(v is not None for v in cases.values()):
        return None

    case_keys  = ["success", "near_miss", "failure"]
    col_colors = {"success": "#1a7a1a", "near_miss": "#b05c00", "failure": "#a00000"}

    fig = plt.figure(figsize=(23, 11))
    gs  = GridSpec(2, 6, figure=fig, height_ratios=[1.1, 1.6],
                   hspace=0.70, wspace=0.42)

    for ci, key in enumerate(case_keys):
        entry = cases[key]
        c     = ci * 2

        if entry is None:
            ax = fig.add_subplot(gs[:, c:c + 2])
            ax.text(0.5, 0.5, f"No {key.replace('_', '-')}\nsample found",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=11, color="gray")
            ax.axis("off")
            continue

        target_s = entry["target"]
        pred_s   = entry["preds"][0]
        top1_tan = _tanimoto_sim(target_s, pred_s)
        rank     = _beam_rank(target_s, entry["preds"])

        # ── Row 0: molecule drawings ──────────────────────────────────────
        ax_gt   = fig.add_subplot(gs[0, c])
        ax_pred = fig.add_subplot(gs[0, c + 1])
        _draw_mol_to_ax(ax_gt,   target_s, title="Ground Truth")
        _draw_mol_to_ax(ax_pred, pred_s,   title=f"Top-1  (Tan={top1_tan:.2f})")

        # ── Row 1: attention heatmap + absorbance spectrum ───────────────
        ax_spec = fig.add_subplot(gs[1, c:c + 2])

        spectra = entry["spectra"]
        if hasattr(spectra, "cpu"):
            spectra = spectra.cpu().numpy()
        spectra_len = len(spectra)

        if wavenumbers is not None:
            x, x_label = wavenumbers, "Wavenumber (cm⁻¹)"
        elif spectra_len == 1625:
            x, x_label = np.linspace(650, 3900, 1625), "Wavenumber (cm⁻¹)"
        else:
            x, x_label = np.arange(spectra_len), "Spectrum Point Index"

        attn = entry.get("attn_weights")
        has_attn = attn is not None and patch_size is not None

        if has_attn:
            if hasattr(attn, "numpy"):
                attn = attn.numpy()

            mean_attn   = attn.mean(axis=0)   # [num_patches]
            num_patches = len(mean_attn)
            gradcam     = entry.get("gradcam")

            full_attn = np.zeros(spectra_len)
            for p in range(num_patches):
                start = p * patch_size
                end   = min(start + patch_size, spectra_len)
                alen  = end - start
                if alen <= 0:
                    break
                if gradcam is not None and gradcam.size >= end:
                    w = np.abs(gradcam[start:end]).astype(float)
                    s = w.sum()
                    w = w / s if s > 0 else np.ones(alen) / alen
                else:
                    w = np.ones(alen) / alen
                full_attn[start:end] = mean_attn[p] * w

            if full_attn.max() > 0:
                full_attn /= full_attn.max()

            im = ax_spec.imshow(
                full_attn[np.newaxis, :],
                aspect="auto",
                cmap="hot_r",
                extent=[float(x[0]), float(x[-1]), 0.5, -0.5],
                interpolation="nearest",
                vmin=0.0, vmax=1.0,
            )
            # No left y-axis ticks — the heatmap row label is redundant
            ax_spec.get_yaxis().set_visible(False)

            # Compact horizontal colorbar inset at upper-left, inside the panel
            #cax = _inset_axes(ax_spec, width="28%", height="6%",
            #                  loc="upper left", borderpad=1.6)
            #cb = plt.colorbar(im, cax=cax, orientation="horizontal")
            #cb.set_label("Attention (norm.)", fontsize=5.5)
            #cb.ax.tick_params(labelsize=5)
            #cb.ax.xaxis.set_ticks_position("bottom")
        else:
            ax_spec.get_yaxis().set_visible(False)

        # Absorbance spectrum on twin right-side axis (no colorbar competing)
        ax2 = ax_spec.twinx()
        ax2.plot(x, spectra, color="steelblue", lw=1.0, alpha=0.80)
        ax2.set_ylabel("Absorbance", color="steelblue", fontsize=8)
        ax2.tick_params(axis="y", labelcolor="steelblue", labelsize=7)
        ax2.set_ylim(bottom=0)
        ax_spec.set_xlabel(x_label, fontsize=8)
        ax_spec.tick_params(axis="x", labelsize=7)

        # Title block — spans both mol columns visually (ax_spec is 2 cols wide)
        if key == "success":
            kind_str = "SUCCESS  ·  top-1 exact match"
        elif key == "near_miss":
            if rank is not None and rank > 1:
                kind_str = f"NEAR-MISS  ·  correct at beam #{rank}"
            else:
                best = max(_tanimoto_sim(target_s, p) for p in entry["preds"])
                kind_str = f"NEAR-MISS  ·  best-beam Tan={best:.2f}"
        else:
            best = max(_tanimoto_sim(target_s, p) for p in entry["preds"])
            kind_str = f"FAILURE  ·  best-beam Tan={best:.2f}"

        ax_spec.set_title(
            f"{kind_str}\n"
            f"GT: {target_s[:55]}{'…' if len(target_s) > 55 else ''}",
            fontsize=7.5, color=col_colors[key], fontweight="bold", pad=5,
        )

    fig.suptitle(
        "Case Study: Representative Prediction Quality  ·  "
        "Success  |  Near-Miss  |  Failure",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    return fig


def create_case_study_figures(
    results: list,
    patch_size: int,
    wavenumbers: Optional[np.ndarray] = None,
    n: int = 3,
) -> list:
    """
    Generate up to ``n`` non-overlapping case-study figures.

    Each figure uses a distinct set of success / near-miss / failure samples
    drawn from ``results`` without replacement across figures.
    """
    all_cases = _select_multiple_case_study_sets(results, n=n)
    figs = []
    for cases in all_cases:
        fig = create_case_study_figure(cases, patch_size, wavenumbers)
        if fig is not None:
            figs.append(fig)
    return figs


def create_fragment_accuracy_figure(agg) -> Optional["Figure"]:
    """
    Create a multi-panel figure summarising fragment-level accuracy.

    Panel layout (2 rows, 2 cols):
      [0,0] Fragment recall/precision/F1 histograms
      [0,1] Top missed fragments bar chart
      [1,0] Top extra (hallucinated) fragments bar chart
      [1,1] Miss rate vs frequency scatter for all fragments

    Parameters
    ----------
    agg : fragment_accuracy.FragmentAggregation

    Returns
    -------
    Figure or None
    """
    if not agg.per_sample:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # --- [0,0] Recall / Precision / F1 distributions ---
    ax = axes[0, 0]
    recalls = [c.recall for c in agg.per_sample]
    precisions = [c.precision for c in agg.per_sample]
    f1s = [c.f1 for c in agg.per_sample]
    bins = np.linspace(0, 1, 30)
    ax.hist(recalls, bins=bins, alpha=0.5, label=f"Recall (mean={agg.mean_recall:.3f})", color="steelblue")
    ax.hist(precisions, bins=bins, alpha=0.5, label=f"Precision (mean={agg.mean_precision:.3f})", color="coral")
    ax.hist(f1s, bins=bins, alpha=0.5, label=f"F1 (mean={agg.mean_f1:.3f})", color="seagreen")
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.set_title("Fragment Recall / Precision / F1 Distribution")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # --- [0,1] Top missed fragments ---
    ax = axes[0, 1]
    if agg.fragment_missing:
        # Label format: use the fragment label (second element of tuple)
        items = agg.fragment_missing.most_common(20)
        labels = [f"{smi[:25]}{'...' if len(smi) > 25 else ''} ({lbl})" for (smi, lbl), _ in items]
        counts = [c for _, c in items]
        y_pos = np.arange(len(labels))
        ax.barh(y_pos, counts, color="indianred", edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Times missed (across all samples)")
        ax.set_title("Top 20 Most Frequently Missed Fragments")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No missed fragments", transform=ax.transAxes,
                ha="center", va="center", fontsize=12)
        ax.set_title("Missed Fragments")

    # --- [1,0] Top extra (hallucinated) fragments ---
    ax = axes[1, 0]
    if agg.fragment_extra:
        items = agg.fragment_extra.most_common(20)
        labels = [f"{smi[:25]}{'...' if len(smi) > 25 else ''} ({lbl})" for (smi, lbl), _ in items]
        counts = [c for _, c in items]
        y_pos = np.arange(len(labels))
        ax.barh(y_pos, counts, color="mediumpurple", edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Times hallucinated (across all samples)")
        ax.set_title("Top 20 Most Frequently Hallucinated Fragments")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No extra fragments", transform=ax.transAxes,
                ha="center", va="center", fontsize=12)
        ax.set_title("Hallucinated Fragments")

    # --- [1,1] Per-fragment miss rate vs frequency ---
    ax = axes[1, 1]
    all_frags = set(agg.fragment_shared) | set(agg.fragment_missing)
    if all_frags:
        frag_totals = []
        frag_miss_rates = []
        for frag in all_frags:
            shared = agg.fragment_shared.get(frag, 0)
            missed = agg.fragment_missing.get(frag, 0)
            total = shared + missed
            if total >= 3:  # min occurrences for meaningful rate
                frag_totals.append(total)
                frag_miss_rates.append(missed / total)

        if frag_totals:
            ax.scatter(frag_totals, frag_miss_rates, alpha=0.5, s=15, color="teal")
            ax.axhline(0.5, color="red", linestyle="--", linewidth=1, alpha=0.7, label="50% miss rate")
            ax.set_xscale("log")
            ax.set_xlabel("Total occurrences (log)")
            ax.set_ylabel("Miss rate")
            ax.set_title("Fragment Miss Rate vs Frequency")
            ax.set_ylim(-0.05, 1.05)
            ax.legend(fontsize=9)
            ax.grid(True, linestyle=":", alpha=0.5)
        else:
            ax.text(0.5, 0.5, "Too few fragments\nfor scatter", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_title("Fragment Miss Rate vs Frequency")
    else:
        ax.text(0.5, 0.5, "No fragment data", transform=ax.transAxes,
                ha="center", va="center")
        ax.set_title("Fragment Miss Rate vs Frequency")

    fig.suptitle(
        f"Fragment-Level Accuracy  |  N={len(agg.per_sample)}  |  "
        f"Recall={agg.mean_recall:.3f}  Precision={agg.mean_precision:.3f}  "
        f"F1={agg.mean_f1:.3f}",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    return fig


def create_fragment_difficulty_figure(
    difficulty_df: "pd.DataFrame",
) -> Optional["Figure"]:
    """
    Visualise fragment difficulty analysis — what's hard even when well-represented.

    Panel layout (2 rows, 2 cols):
      [0,0] Miss rate vs heteroatom ratio (colour=context diversity)
      [0,1] Miss rate vs rotatable bonds (colour=n_heavy)
      [1,0] Miss rate by fragment class (label column)
      [1,1] Top difficult fragments: miss rate bar chart with descriptor annotations

    Parameters
    ----------
    difficulty_df : pd.DataFrame
        Output of ``fragment_accuracy.analyze_fragment_difficulty``.

    Returns
    -------
    Figure or None
    """
    if difficulty_df is None or difficulty_df.empty:
        return None

    df = difficulty_df.copy()

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # --- [0,0] Miss rate vs heteroatom ratio ---
    ax = axes[0, 0]
    if "hetero_ratio" in df.columns and "context_diversity" in df.columns:
        sc = ax.scatter(
            df["hetero_ratio"], df["miss_rate"],
            c=df["context_diversity"], cmap="viridis",
            s=np.clip(df["total"] / df["total"].max() * 200, 15, 200),
            alpha=0.7, edgecolors="white", linewidths=0.5,
        )
        plt.colorbar(sc, ax=ax, label="Context diversity", shrink=0.8)
        ax.set_xlabel("Heteroatom ratio (non-C,H / heavy atoms)")
        ax.set_ylabel("Miss rate")
        ax.set_title("Difficulty vs Heteroatom Density")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "Descriptor data\nnot available", transform=ax.transAxes,
                ha="center", va="center")

    # --- [0,1] Miss rate vs rotatable bonds ---
    ax = axes[0, 1]
    if "n_rotatable" in df.columns and "n_heavy" in df.columns:
        sc = ax.scatter(
            df["n_rotatable"], df["miss_rate"],
            c=df["n_heavy"], cmap="plasma",
            s=np.clip(df["total"] / df["total"].max() * 200, 15, 200),
            alpha=0.7, edgecolors="white", linewidths=0.5,
        )
        plt.colorbar(sc, ax=ax, label="Heavy atom count", shrink=0.8)
        ax.set_xlabel("Rotatable bonds")
        ax.set_ylabel("Miss rate")
        ax.set_title("Difficulty vs Conformational Flexibility")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle=":", alpha=0.5)
        # Jitter x slightly for overlapping integer values
        ax.set_xticks(range(int(df["n_rotatable"].max()) + 1))
    else:
        ax.text(0.5, 0.5, "Descriptor data\nnot available", transform=ax.transAxes,
                ha="center", va="center")

    # --- [1,0] Miss rate by fragment class ---
    ax = axes[1, 0]
    if "label" in df.columns:
        class_stats = df.groupby("label").agg(
            mean_miss=("miss_rate", "mean"),
            n_frags=("miss_rate", "count"),
            total_occ=("total", "sum"),
        ).sort_values("mean_miss", ascending=True)

        y_pos = np.arange(len(class_stats))
        ax.barh(
            y_pos, class_stats["mean_miss"],
            color="teal", edgecolor="white", alpha=0.8,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(
            [f"{lbl}  (n={int(row.n_frags)}, occ={int(row.total_occ)})"
             for lbl, row in class_stats.iterrows()],
            fontsize=9,
        )
        ax.set_xlabel("Mean miss rate")
        ax.set_title("Miss Rate by Fragment Category")
        ax.set_xlim(0, 1)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No label data", transform=ax.transAxes,
                ha="center", va="center")

    # --- [1,1] Top difficult fragments ---
    ax = axes[1, 1]
    top = df.head(15)
    if not top.empty:
        y_pos = np.arange(len(top))
        ax.barh(y_pos, top["miss_rate"], color="indianred", edgecolor="white", alpha=0.85)
        labels = []
        for _, r in top.iterrows():
            smi = r["fragment_smiles"]
            smi_short = smi[:20] + "..." if len(smi) > 20 else smi
            parts = [smi_short]
            if "n_hetero" in r and not np.isnan(r.get("n_hetero", float("nan"))):
                parts.append(f"het={int(r['n_hetero'])}")
            if "n_rotatable" in r and not np.isnan(r.get("n_rotatable", float("nan"))):
                parts.append(f"rot={int(r['n_rotatable'])}")
            if "context_diversity" in r:
                parts.append(f"ctx={int(r['context_diversity'])}")
            parts.append(f"n={int(r['total'])}")
            labels.append("  ".join(parts))
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Miss rate")
        ax.set_title("Top 15 Hardest Fragments (among frequent)")
        ax.set_xlim(0, 1)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center")

    fig.suptitle(
        f"Fragment Difficulty Analysis  |  "
        f"{len(df)} well-represented fragments",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Fragment label display names (shared across the three new figures below)
# ---------------------------------------------------------------------------
_FRAG_LABEL_DISPLAY = {
    "aromatic":                      "Aromatic",
    "non_aromatic_ring":             "Non-Arom. Ring",
    "aliphatic":                     "Aliphatic",
    "aromatic_substituent":          "Arom. Subst.",
    "non_aromatic_ring_substituent": "Ring Subst.",
}

def create_fragment_class_confusion(agg) -> Optional["Figure"]:
    """Heatmap showing cross-class co-occurrence of missed and hallucinated fragments.

    Each sample contributes to cell [X, Y] whenever at least one GT fragment of
    class X was missing *and* at least one predicted fragment of class Y was
    extra (hallucinated) in the same sample.  Left panel shows raw co-occurrence
    counts; right panel normalises each row so the diagonal reads as
    "missed X → hallucinated X" rate.

    Parameters
    ----------
    agg : fragment_accuracy.FragmentAggregation
    """
    all_labels_set: set[str] = set()
    for (_, lbl) in agg.fragment_shared:
        all_labels_set.add(lbl)
    for (_, lbl) in agg.fragment_missing:
        all_labels_set.add(lbl)
    for (_, lbl) in agg.fragment_extra:
        all_labels_set.add(lbl)

    if not all_labels_set:
        return None

    all_labels = sorted(all_labels_set)
    n = len(all_labels)
    label_idx = {l: i for i, l in enumerate(all_labels)}

    matrix = np.zeros((n, n), dtype=float)

    for comp in agg.per_sample:
        missing_classes = set(lbl for (_, lbl) in comp.missing)
        extra_classes   = set(lbl for (_, lbl) in comp.extra)
        for mc in missing_classes:
            for ec in extra_classes:
                if mc in label_idx and ec in label_idx:
                    matrix[label_idx[mc], label_idx[ec]] += 1

    if matrix.sum() == 0:
        return None

    row_sums = matrix.sum(axis=1, keepdims=True)
    norm_matrix = np.where(row_sums > 0, matrix / row_sums, 0.0)

    display_labels = [_FRAG_LABEL_DISPLAY.get(l, l) for l in all_labels]
    thresh_raw  = matrix.max() * 0.6
    thresh_norm = 0.6

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for ax, mat, title, vmax, thresh, fmt in [
        (axes[0], matrix,      "Raw co-occurrence counts",        None,  thresh_raw,  lambda v: str(int(v))),
        (axes[1], norm_matrix, "Row-normalised (fraction of samples)", 1.0, thresh_norm, lambda v: f"{v:.2f}"),
    ]:
        im = ax.imshow(mat, cmap="Blues", aspect="auto",
                       vmin=0, vmax=vmax if vmax else mat.max() or 1)
        plt.colorbar(im, ax=ax, shrink=0.8)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(display_labels, rotation=40, ha="right", fontsize=10)
        ax.set_yticklabels(display_labels, fontsize=10)
        ax.set_xlabel("Hallucinated label class", fontsize=11)
        ax.set_ylabel("Missed label class (GT)", fontsize=11)
        ax.set_title(title, fontsize=11)
        for i in range(n):
            for j in range(n):
                val = mat[i, j]
                ax.text(j, i, fmt(val), ha="center", va="center", fontsize=9,
                        color="white" if val > thresh else "black")

    fig.suptitle(
        "Fragment Class Confusion  —  "
        "row: GT class missed  ·  col: predicted class hallucinated",
        fontsize=12, y=1.02,
    )
    plt.tight_layout()
    return fig


def create_fragment_class_breakdown(agg) -> Optional["Figure"]:
    """Per-class paired breakdown: top missed vs top hallucinated fragments.

    For each label class that has errors, two side-by-side horizontal bar
    charts show the most frequently missed GT fragments (left, red) and the
    most frequently hallucinated predicted fragments (right, purple).

    Given that same-class substitutions dominate the confusion matrix, this
    figure exposes the specific fragment-level patterns within each class —
    which exact fragments of each structural type are systematically lost
    and what the model predicts in their place.

    Parameters
    ----------
    agg : fragment_accuracy.FragmentAggregation
    """
    from collections import defaultdict, Counter

    class_missed: defaultdict[str, Counter] = defaultdict(Counter)
    class_extra:  defaultdict[str, Counter] = defaultdict(Counter)

    for (smi, lbl), cnt in agg.fragment_missing.items():
        class_missed[lbl][smi] += cnt
    for (smi, lbl), cnt in agg.fragment_extra.items():
        class_extra[lbl][smi] += cnt

    classes = sorted(set(class_missed) | set(class_extra))
    if not classes:
        return None

    TOP_K = 8
    n_classes = len(classes)
    fig, axes = plt.subplots(n_classes, 2, figsize=(18, 3.2 * n_classes),
                              squeeze=False)

    for row, lbl in enumerate(classes):
        display_name = _FRAG_LABEL_DISPLAY.get(lbl, lbl)
        for col, (counter, bar_color, side_label) in enumerate([
            (class_missed[lbl], "indianred",   "Top Missed"),
            (class_extra[lbl],  "mediumpurple", "Top Hallucinated"),
        ]):
            ax = axes[row, col]
            items = counter.most_common(TOP_K)
            if items:
                smi_labels = [
                    (s[:32] + "…" if len(s) > 32 else s) for s, _ in items
                ]
                counts = [c for _, c in items]
                y_pos = np.arange(len(smi_labels))
                ax.barh(y_pos, counts, color=bar_color, edgecolor="white", alpha=0.85)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(smi_labels, fontsize=8)
                ax.invert_yaxis()
                ax.set_xlabel("Count", fontsize=9)
            else:
                ax.text(0.5, 0.5, "—", transform=ax.transAxes,
                        ha="center", va="center", fontsize=14, color="#aaaaaa")
                ax.set_yticks([])
            ax.set_title(f"{display_name}  —  {side_label}", fontsize=10)
            ax.grid(axis="x", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Fragment Error Breakdown by Structural Class  —  "
        "left: most frequently missed  ·  right: most frequently hallucinated",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    return fig


def create_fragment_count_figure(agg, active_ks=None) -> Optional["Figure"]:
    """Per-beam fragment count and sample error-category breakdown.

    Panel layout (1 row x 2 cols):
      [0] Stacked bar — fraction of samples in each error category per beam
          (perfect / hallucinated_only / missing_only / both)
      [1] Box plot — distribution of (pred_fragment_count - GT_fragment_count) per beam

    The four error categories are:
      perfect           — all GT fragments present, no extras   (recall=1, precision=1)
      hallucinated_only — all GT fragments present but extras   (recall=1, precision<1)
      missing_only      — some GT fragments absent, no extras   (recall<1, precision=1)
      both              — some GT fragments absent AND extras    (recall<1, precision<1)

    Parameters
    ----------
    agg : fragment_accuracy.FragmentAggregation
    active_ks : list[int] | None
        1-based beam positions to plot.  None → all beams up to 20.
    """
    if not agg.per_beam_count_deltas:
        return None

    all_beam_idxs = sorted(agg.per_beam_count_deltas.keys())
    if active_ks is None:
        ks_0 = all_beam_idxs[:20]
    else:
        ks_0 = sorted(k - 1 for k in active_ks if (k - 1) in agg.per_beam_count_deltas)

    if not ks_0:
        return None

    xlabels = [f"Beam {k + 1}" for k in ks_0]

    _CATS   = ["perfect", "hallucinated_only", "missing_only", "both"]
    _CLABELS = ["Perfect", "Recall=1 + extras", "Missing only", "Missing + extras"]
    _COLORS  = ["#4caf50", "#ff9800", "#ef5350", "#7b1fa2"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- [0] Stacked category bar ---
    ax = axes[0]
    fracs = {cat: [] for cat in _CATS}
    for k in ks_0:
        cats = agg.per_beam_categories.get(k, []) if agg.per_beam_categories else []
        n_k = len(cats) or 1
        for cat in _CATS:
            fracs[cat].append(cats.count(cat) / n_k)

    x = np.arange(len(ks_0))
    bottom = np.zeros(len(ks_0))
    for cat, clabel, color in zip(_CATS, _CLABELS, _COLORS):
        vals = np.array(fracs[cat])
        ax.bar(x, vals, bottom=bottom, color=color, edgecolor="white",
               linewidth=0.5, label=clabel, alpha=0.88)
        for xi, (v, b) in enumerate(zip(vals, bottom)):
            if v > 0.06:
                ax.text(xi, b + v / 2, f"{v:.0%}", ha="center", va="center",
                        fontsize=8, color="white")
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of samples", fontsize=11)
    ax.set_title("Sample Error Category by Beam", fontsize=11)
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # --- [1] Box plot of count deltas ---
    ax = axes[1]
    data = [agg.per_beam_count_deltas.get(k, []) for k in ks_0]
    ax.boxplot(
        data,
        positions=np.arange(len(ks_0)),
        patch_artist=True,
        widths=0.5,
        boxprops=dict(facecolor="#90caf9", alpha=0.75),
        medianprops=dict(color="navy", linewidth=2),
        flierprops=dict(marker=".", markersize=3, alpha=0.35),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
    )
    ax.axhline(0, color="red", linestyle="--", linewidth=1.2, alpha=0.7,
               label="Zero delta (ideal)")
    for i, d in enumerate(data):
        if d:
            ax.text(i, float(np.mean(d)), f"μ={np.mean(d):+.2f}",
                    ha="center", va="bottom", fontsize=8, color="navy")
    ax.set_xticks(np.arange(len(ks_0)))
    ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_ylabel("Predicted fragment count − GT count", fontsize=11)
    ax.set_title("Fragment Count Delta by Beam", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Summary stats for suptitle (best-beam, derived from per_sample)
    n = len(agg.per_sample)
    n_perfect    = sum(1 for c in agg.per_sample if not c.missing and not c.extra)
    n_perf_recall = sum(1 for c in agg.per_sample if not c.missing)
    n_hall_only  = sum(1 for c in agg.per_sample if not c.missing and c.extra)

    fig.suptitle(
        f"Fragment Count Analysis  |  N={n}  |  best-beam: "
        f"perfect={n_perfect/n:.1%}  "
        f"recall=1: {n_perf_recall/n:.1%}  "
        f"hallucination-only: {n_hall_only/n:.1%}",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    return fig


def create_mcs_residual_figure(aggregation) -> Optional["Figure"]:
    """
    Create a multi-panel figure summarising MCS residual analysis.

    Panel layout (2 rows, 2 cols):
      [0,0] MCS coverage histogram — fraction of target heavy atoms recovered
      [0,1] Residual category bar chart — aggregated error type counts
      [1,0] Coverage vs molecule size scatter
      [1,1] Residual co-occurrence heatmap (top pairs)

    Parameters
    ----------
    aggregation : mcs_analysis.MCSAggregation
        Output of ``mcs_analysis.analyze_beams``.

    Returns
    -------
    Figure or None
        None if no data is available.
    """
    if len(aggregation.per_sample) == 0:
        return None

    coverages = aggregation.coverages
    residual_counts = aggregation.residual_counts

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # --- [0,0] Coverage histogram ---
    ax = axes[0, 0]
    ax.hist(coverages, bins=40, color="steelblue", edgecolor="white", alpha=0.85)
    ax.axvline(np.mean(coverages), color="red", linestyle="--", lw=1.5,
               label=f"Mean = {np.mean(coverages):.3f}")
    ax.axvline(np.median(coverages), color="orange", linestyle="--", lw=1.5,
               label=f"Median = {np.median(coverages):.3f}")
    ax.set_xlabel("MCS Coverage (fraction of target heavy atoms)")
    ax.set_ylabel("Count")
    ax.set_title("Best-Beam MCS Coverage Distribution")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # --- [0,1] Residual category bar chart ---
    ax = axes[0, 1]
    if residual_counts:
        labels, counts = zip(*residual_counts.most_common(20))
        y_pos = np.arange(len(labels))
        ax.barh(y_pos, counts, color="coral", edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Count (across all samples)")
        ax.set_title("Residual Error Categories (top 20)")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No residuals\n(all perfect MCS)", transform=ax.transAxes,
                ha="center", va="center", fontsize=12)
        ax.set_title("Residual Error Categories")

    # --- [1,0] Coverage vs molecule size ---
    ax = axes[1, 0]
    ha_counts = [r.num_target_heavy for r in aggregation.per_sample]
    ax.scatter(ha_counts, coverages, alpha=0.4, s=12, color="teal")
    ax.set_xlabel("Target Heavy Atom Count")
    ax.set_ylabel("Best-Beam MCS Coverage")
    ax.set_title("MCS Coverage vs Molecule Complexity")
    ax.grid(True, linestyle=":", alpha=0.5)

    # --- [1,1] Co-occurrence heatmap ---
    ax = axes[1, 1]
    co = aggregation.residual_co_occurrence
    if co:
        top_pairs = co.most_common(15)
        pair_labels = [f"{a}\n+ {b}" for (a, b), _ in top_pairs]
        pair_vals = [v for _, v in top_pairs]

        y_pos = np.arange(len(pair_labels))
        ax.barh(y_pos, pair_vals, color="mediumpurple", edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(pair_labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Co-occurrence count")
        ax.set_title("Residual Co-occurrence (top 15 pairs)")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    else:
        ax.text(0.5, 0.5, "No co-occurring\nresiduals", transform=ax.transAxes,
                ha="center", va="center", fontsize=12)
        ax.set_title("Residual Co-occurrence")

    fig.suptitle(
        f"MCS Residual Analysis  |  N={len(aggregation.per_sample)}  |  "
        f"Mean coverage={np.mean(coverages):.3f}",
        fontsize=13, y=1.01,
    )
    plt.tight_layout()
    return fig


def create_func_groups_figure(
    results_df: pd.DataFrame,
) -> Figure:
    """
    Analyzes functional group prediction performance and creates a bar plot artifact.

    Calculates precision, recall, and F1 score for a predefined list of functional
    groups by comparing target SMILES to predicted SMILES.
    """
    true_smiles_list = results_df['target']
    pred_smiles_list = results_df['preds']
    
    # Ensure we are working with Top-1 predictions if a list of lists is provided
    if any(isinstance(el, list) for el in pred_smiles_list):
        pred_smiles_list = [item[0] for item in pred_smiles_list]

    # Store TP, FP, FN counts for each group (uses shared _FG_PATTERNS)
    results = {name: {'TP': 0, 'FP': 0, 'FN': 0} for name in _FG_PATTERNS}

    # Iterate over all SMILES pairs
    for true_smiles, pred_smiles in zip(true_smiles_list, pred_smiles_list):
        true_mol = Chem.MolFromSmiles(true_smiles)
        pred_mol = Chem.MolFromSmiles(pred_smiles)

        # Skip if either SMILES is invalid
        if not true_mol or not pred_mol:
            continue

        for name, patt in _FG_PATTERNS.items():
            has_true = true_mol.HasSubstructMatch(patt)
            has_pred = pred_mol.HasSubstructMatch(patt)

            if has_true and has_pred:
                results[name]['TP'] += 1
            elif not has_true and has_pred:
                results[name]['FP'] += 1
            elif has_true and not has_pred:
                results[name]['FN'] += 1

    # Calculate metrics
    metrics = []
    for name, counts in results.items():
        tp, fp, fn = counts['TP'], counts['FP'], counts['FN']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics.append({'Group': name, 'Precision': precision, 'Recall': recall, 'F1 Score': f1})

    metrics_df = pd.DataFrame(metrics).set_index('Group')
    
    # Create the bar plot
    fig, ax = plt.subplots(figsize=(20, 10))
    metrics_df.plot(kind='bar', ax=ax, width=0.8)
    
    ax.set_title('Functional Group Prediction Performance', fontsize=20)
    ax.set_ylabel('Score', fontsize=16)
    ax.set_xlabel('Functional Group', fontsize=16)
    plt.xticks(rotation=45, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend(title='Metric', fontsize=12)
    plt.tight_layout()
    
    return fig

def create_internal_diversity_histogram(
    all_int_divs: List
) -> Figure:
    fig = plt.figure(figsize=(8, 6))
    sns.histplot(all_int_divs, kde=True, color="skyblue")
    plt.title("Distribution of Beam Internal Diversity")
    plt.xlabel("Internal Diversity (1 - Avg Pairwise Tanimoto)")
    
    return fig

def create_property_distribution_plot(
    results_df: pd.DataFrame
) -> Figure:
    """
    Plots the distribution of chemical properties (Ground Truth vs Generated).
    
    additionally plots:
    1. MW Parity: Target MW vs Mean Predicted MW (with std dev bars)
    2. MW Deviation: Histogram of (Predicted - Target) differences
    """
    
    true_smiles_list = results_df['target']
    pred_smiles_lists = results_df['preds'] # List of lists

    # --- Data Containers for Global Distributions ---
    global_true_props = {'mw': [], 'logp': [], 'hbd': []}
    global_pred_props = {'mw': [], 'logp': [], 'hbd': []}
    
    # --- Data Containers for Per-Target Analysis ---
    # Stores (Target_MW, Mean_Pred_MW, Std_Pred_MW, List_of_Deltas)
    target_mws = []
    pred_mw_means = []
    pred_mw_stds = []
    all_mw_deltas = [] # Flattened list of (Pred_MW - Target_MW)

    print("Calculating properties...")

    # --- Iterate Row-by-Row to capture "Per Set" relationships ---
    for t_smi, p_smiles_list in zip(true_smiles_list, pred_smiles_lists):
        
        # 1. Process Target
        t_mol = Chem.MolFromSmiles(t_smi)
        if not t_mol: 
            continue
            
        t_mw = Descriptors.MolWt(t_mol)
        t_logp = Descriptors.MolLogP(t_mol)
        t_hbd = Descriptors.NumHDonors(t_mol)
        
        # Add to global lists
        global_true_props['mw'].append(t_mw)
        global_true_props['logp'].append(t_logp)
        global_true_props['hbd'].append(t_hbd)
        
        # 2. Process Predictions for this specific target
        current_set_mws = []
        
        # Handle case where p_smiles_list might be a string (if single beam) or list
        if isinstance(p_smiles_list, str):
            p_smiles_list = [p_smiles_list]
            
        for p_smi in p_smiles_list:
            p_mol = Chem.MolFromSmiles(p_smi)
            if not p_mol:
                continue
            
            p_mw = Descriptors.MolWt(p_mol)
            
            # Add to global lists
            global_pred_props['mw'].append(p_mw)
            global_pred_props['logp'].append(Descriptors.MolLogP(p_mol))
            global_pred_props['hbd'].append(Descriptors.NumHDonors(p_mol))
            
            # Add to local list for this row
            current_set_mws.append(p_mw)
            all_mw_deltas.append(p_mw - t_mw)

        # 3. Calculate statistics for this specific set of predictions
        if current_set_mws:
            target_mws.append(t_mw)
            pred_mw_means.append(np.mean(current_set_mws))
            pred_mw_stds.append(np.std(current_set_mws))

    if len(global_pred_props['mw']) == 0:
        print("No valid predicted molecules found. Skipping plots.")
        return

    # --- Create Figure (2 Rows, 3 Columns) ---
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # === ROW 1: Global Distributions ===
    plot_specs = [
        ('mw', 'Global MW Distribution', axes[0, 0]),
        ('logp', 'Global LogP Distribution', axes[0, 1]),
        ('hbd', 'Global HBD Distribution', axes[0, 2])
    ]
    
    for key, title, ax in plot_specs:
        min_val = min(np.min(global_true_props[key]), np.min(global_pred_props[key]))
        max_val = max(np.max(global_true_props[key]), np.max(global_pred_props[key]))
        
        if key == 'hbd':
            bins = np.arange(int(min_val) - 1, int(max_val) + 2)
        else:
            bins = np.linspace(min_val, max_val, 40)
        
        ax.hist(global_true_props[key], bins=bins, alpha=0.5, label='Ground Truth', density=True, color='blue')
        ax.hist(global_pred_props[key], bins=bins, alpha=0.5, label='Predicted', density=True, color='red')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, linestyle=':', alpha=0.6)

    # === ROW 2: Per-Target Analysis ===

    # --- Plot 4: Parity Plot (Target MW vs Predicted Mean MW) ---
    ax_parity = axes[1, 0]
    
    # Scatter plot of Means
    ax_parity.errorbar(
        target_mws, 
        pred_mw_means, 
        yerr=pred_mw_stds,
        fmt='o', 
        alpha=0.5, 
        color='purple', 
        ecolor='gray', 
        elinewidth=1, 
        capsize=2,
        markersize=4,
        label='Pred Mean ± StdDev'
    )
    
    # Add diagonal identity line
    min_mw = min(min(target_mws), min(pred_mw_means))
    max_mw = max(max(target_mws), max(pred_mw_means))
    ax_parity.plot([min_mw, max_mw], [min_mw, max_mw], 'k--', lw=2, label='Identity (Perfect)')
    
    ax_parity.set_title("MW Parity (Variation per Target)", fontsize=12, fontweight='bold')
    ax_parity.set_xlabel("Target MW")
    ax_parity.set_ylabel("Predicted MW (Mean of Top-k)")
    ax_parity.legend()
    ax_parity.grid(True)

    # --- Plot 5: Deviation Histogram (Mass Bias) ---
    ax_delta = axes[1, 1]
    ax_delta.hist(all_mw_deltas, bins=50, color='orange', alpha=0.7, density=True)
    ax_delta.axvline(0, color='k', linestyle='--', linewidth=2)
    
    mean_delta = np.mean(all_mw_deltas)
    ax_delta.set_title(f"MW Deviation (Pred - Target)\nMean Shift: {mean_delta:.2f} Da", fontsize=12, fontweight='bold')
    ax_delta.set_xlabel("Delta MW (Daltons)")
    ax_delta.set_ylabel("Density")
    ax_delta.grid(True, linestyle=':', alpha=0.6)

    # --- Plot 6: MW Variance vs Target Size (Does model get more confused on large mols?) ---
    ax_var = axes[1, 2]
    ax_var.scatter(target_mws, pred_mw_stds, alpha=0.6, color='green')
    ax_var.set_title("Prediction Uncertainty vs Molecule Size", fontsize=12, fontweight='bold')
    ax_var.set_xlabel("Target MW")
    ax_var.set_ylabel("Std Dev of Predicted MWs")
    ax_var.grid(True)

    fig.suptitle('Generative Model Evaluation: Global vs Local Properties', fontsize=16, y=1.02)
    plt.tight_layout()

    return fig


# ===========================================================================
# MoE Expert Analysis Plotting Functions
# ===========================================================================

def create_expert_fg_heatmap(
    heatmap: np.ndarray,
    fg_names: List[str],
    layer_name: str,
) -> Optional[Figure]:
    """
    Expert × Functional-Group attribution heatmap.

    heatmap : [E, F]  where heatmap[e, f] = P(FG_f | expert e was selected).
    """
    E, F = heatmap.shape
    fig, ax = plt.subplots(figsize=(max(12, F * 0.75), max(4, E * 0.65 + 2.0)))
    sns.heatmap(
        heatmap,
        ax=ax,
        xticklabels=fg_names,
        yticklabels=[f"E{i}" for i in range(E)],
        cmap="YlOrRd",
        vmin=0.0,
        annot=True,
        fmt=".2f",
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"label": "P(FG | Expert selected)", "shrink": 0.6},
    )
    ax.set_title(f"Expert → Functional Group Attribution  |  {layer_name}", fontsize=11)
    ax.set_xlabel("Functional Group")
    ax.set_ylabel("Expert ID")
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    return fig


def create_expert_umap_figure(
    emb1: np.ndarray,
    expert_ids1: np.ndarray,
    n_experts: int,
    emb2: np.ndarray,
    tok_expert_ids: np.ndarray,
    fg_labels: np.ndarray,
    n_experts2: int,
    layer_name: str,
) -> Optional[Figure]:
    """
    Two-panel UMAP figure.

    Left  : expert-level embedding [N*K, D] colored by expert_id.
    Right : token-level embedding [N, D] (rank-0 expert output) colored by FG label.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # --- Panel 1: colored by expert ID ---
    ax = axes[0]
    cmap_exp = plt.cm.get_cmap('tab10', n_experts)
    for eid in range(n_experts):
        mask = expert_ids1 == eid
        if mask.sum() > 0:
            ax.scatter(
                emb1[mask, 0], emb1[mask, 1],
                color=cmap_exp(eid), label=f"E{eid}",
                s=5, alpha=0.5, linewidths=0, rasterized=True,
            )
    ax.set_title(f"Expert Outputs UMAP — colored by Expert ID\n{layer_name}", fontsize=10)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(markerscale=4, fontsize=8, ncol=2)
    ax.set_xticks([]); ax.set_yticks([])

    # --- Panel 2: colored by FG label ---
    ax = axes[1]
    unique_fgs = sorted(set(fg_labels))
    cmap_fg = plt.cm.get_cmap('tab20', max(len(unique_fgs), 2))
    for i, fg in enumerate(unique_fgs):
        mask = fg_labels == fg
        if mask.sum() > 0:
            ax.scatter(
                emb2[mask, 0], emb2[mask, 1],
                color=cmap_fg(i), label=fg,
                s=7, alpha=0.6, linewidths=0, rasterized=True,
            )
    ax.set_title(f"Top-1 Expert Outputs UMAP — colored by Functional Group\n{layer_name}", fontsize=10)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(
        markerscale=3, fontsize=7, ncol=2,
        bbox_to_anchor=(1.03, 1.0), loc='upper left', borderaxespad=0.,
    )

    plt.tight_layout(rect=[0, 0, 0.88, 1])
    return fig


def create_routing_entropy_figure(
    entropy_vals: Dict[str, float],
    gini_vals: Dict[str, float],
    layer_meta: Dict[str, dict],
) -> Optional[Figure]:
    """
    Side-by-side bar charts of routing entropy and Gini coefficient per layer.
    Decoder layers are blue, encoder layers are coral.
    A dashed line marks theoretical maximum entropy for comparison.
    """
    if not entropy_vals:
        return None

    names = list(entropy_vals.keys())
    short_names = [
        n.replace('transformer_encoder.layers.', 'Enc')
         .replace('transformer_decoder.layers.', 'Dec')
         .replace('.feed_forward', '')
        for n in names
    ]
    ent_vals = [entropy_vals[n] for n in names]
    gin_vals  = [gini_vals[n] for n in names]
    colors    = ['steelblue' if layer_meta[n]["is_decoder"] else 'coral' for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.bar(range(len(names)), ent_vals, color=colors, edgecolor='white', alpha=0.85)
    # Per-layer max-entropy reference (log of num_experts)
    for i, name in enumerate(names):
        E = layer_meta[name]["num_experts"]
        ax.hlines(math.log(E), i - 0.4, i + 0.4,
                  colors='dimgray', linestyles='--', linewidth=1.2)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short_names, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel("Routing Entropy (nats)")
    ax.set_title("Expert Routing Entropy per Layer\n(-- = theoretical max,  blue=decoder,  coral=encoder)")
    ax.grid(axis='y', linestyle=':', alpha=0.5)

    ax = axes[1]
    ax.bar(range(len(names)), gin_vals, color=colors, edgecolor='white', alpha=0.85)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short_names, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel("Gini Coefficient  (0 = equal,  1 = collapsed)")
    ax.set_title("Expert Routing Gini per Layer\n(blue=decoder,  coral=encoder)")
    ax.set_ylim(0, 1)
    ax.grid(axis='y', linestyle=':', alpha=0.5)

    plt.tight_layout()
    return fig


def create_expert_similarity_figure(
    mean_gram: np.ndarray,
    layer_name: str,
    n_experts: int,
) -> Optional[Figure]:
    """
    Pairwise mean cosine similarity between expert outputs [K, K].
    Diagonal is always 1.0 (self-similarity).  Off-diagonal values near 1
    indicate redundant experts; values near 0 indicate diverse experts.
    """
    K = mean_gram.shape[0]
    labels = [f"E{i}" for i in range(K)]

    fig, ax = plt.subplots(figsize=(max(5, K * 0.8 + 1.5), max(4, K * 0.75 + 1.5)))
    sns.heatmap(
        mean_gram,
        ax=ax,
        xticklabels=labels,
        yticklabels=labels,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0, vmax=1.0,
        annot=True,
        fmt=".2f",
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "Mean Cosine Similarity", "shrink": 0.7},
    )
    ax.set_title(
        f"Expert Output Pairwise Cosine Similarity  |  {layer_name}\n"
        f"(near 1 = redundant,  near 0 = diverse)",
        fontsize=10,
    )
    plt.tight_layout()
    return fig


def create_losn_weights_figure(
    weights: np.ndarray,
    layer_name: str,
) -> Optional[Figure]:
    """
    LOSN rank combination weights: raw learned values (left) and
    the softmax-normalised effective blend (right).

    Rank 0 = output from the expert the gate is most confident about.
    """
    K = len(weights)
    rank_labels = [f"Rank {i}" for i in range(K)]

    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()

    soft_w = _softmax(weights)

    fig, axes = plt.subplots(1, 2, figsize=(max(8, K * 1.0 + 2), 4))

    ax = axes[0]
    bar_colors = ['steelblue' if w >= 0 else 'coral' for w in weights]
    ax.bar(range(K), weights, color=bar_colors, edgecolor='white', alpha=0.9)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(range(K))
    ax.set_xticklabels(rank_labels, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel("Learned weight (raw)")
    ax.set_title("LOSN Rank Weights  (raw)")
    ax.grid(axis='y', linestyle=':', alpha=0.5)

    ax = axes[1]
    ax.bar(range(K), soft_w, color='mediumseagreen', edgecolor='white', alpha=0.9)
    ax.set_xticks(range(K))
    ax.set_xticklabels(rank_labels, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel("Effective blend weight (softmax)")
    ax.set_title("LOSN Rank Weights  (softmax-normalised)")
    ax.set_ylim(0, max(soft_w.max() * 1.15, 0.05))
    ax.grid(axis='y', linestyle=':', alpha=0.5)

    fig.suptitle(f"LOSN Rank Combination Weights  |  {layer_name}", fontsize=11, y=1.02)
    plt.tight_layout()
    return fig


def create_chimp_capacities_figure(
    v_np: np.ndarray,
    w_pairs_np: np.ndarray,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    K: int,
    layer_name: str,
) -> Optional[Figure]:
    """
    2-Additive Choquet fuzzy measure parameters.

    Left : singleton importance per expert — mean ± std across feature groups.
          Higher v(i) means expert i carries more individual weight.
    Right: pairwise interaction matrix — mean across groups.
          Positive w(i,j) = synergy (expert pair adds value beyond sum of parts).
          Negative w(i,j) = redundancy (expert pair is less useful than expected).

    v_np      : [G, K]  normalised singleton capacities.
    w_pairs_np: [G, P]  normalised pairwise interaction terms.
    i_idx     : [P]     row indices of expert pairs.
    j_idx     : [P]     col indices of expert pairs.
    """
    v_mean = v_np.mean(axis=0)      # [K]
    v_std  = v_np.std(axis=0)       # [K]
    w_mean = w_pairs_np.mean(axis=0)  # [P]

    # Reconstruct symmetric [K, K] pairwise matrix
    W_mat = np.zeros((K, K))
    for p, (i, j) in enumerate(zip(i_idx, j_idx)):
        W_mat[i, j] = w_mean[p]
        W_mat[j, i] = w_mean[p]

    fig, axes = plt.subplots(1, 2, figsize=(max(14, K * 1.1 + 6), max(4, K * 0.7 + 2)))

    # --- Panel 1: Singleton importances ---
    ax = axes[0]
    x = np.arange(K)
    ax.bar(x, v_mean, color='steelblue', edgecolor='white', alpha=0.85)
    ax.errorbar(x, v_mean, yerr=v_std, fmt='none', color='black',
                capsize=4, linewidth=1.5, label=f'±1 std  (G={v_np.shape[0]} groups)')
    ax.set_xticks(x)
    ax.set_xticklabels([f"E{i}" for i in range(K)], fontsize=9)
    ax.set_ylabel("Singleton capacity v(i)  [mean ± std across feature groups]")
    ax.set_title("Expert Singleton Importance\n(normalised; higher = more individually important)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    ax.grid(axis='y', linestyle=':', alpha=0.5)

    # --- Panel 2: Pairwise interaction heatmap ---
    ax = axes[1]
    exp_labels = [f"E{i}" for i in range(K)]
    vmax = max(float(np.abs(W_mat).max()), 1e-6)
    W_display = np.where(np.eye(K, dtype=bool), np.nan, W_mat)

    im = ax.imshow(W_display, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
    ax.set_xticks(range(K)); ax.set_xticklabels(exp_labels, fontsize=9)
    ax.set_yticks(range(K)); ax.set_yticklabels(exp_labels, fontsize=9)
    for i in range(K):
        for j in range(K):
            if i != j:
                ax.text(j, i, f"{W_mat[i, j]:.3f}", ha='center', va='center', fontsize=7)
    plt.colorbar(
        im, ax=ax, shrink=0.7,
        label='Interaction w(i,j)  [mean across groups]\n(+) synergy   (–) redundancy',
    )
    ax.set_title("Pairwise Expert Interactions\n(mean across feature groups)")

    fig.suptitle(
        f"2-Additive Choquet Capacities  |  {layer_name}  |  G={v_np.shape[0]} groups",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()
    return fig


def create_aggregate_token_attention_map(
    results: list,
    patch_size: int,
    wavenumbers: Optional[np.ndarray] = None,
) -> Optional["Figure"]:
    """
    Compute mean attention profiles per SMILES token category across all correct
    predictions and visualise as a single heatmap.

    Analogous to :func:`create_aggregate_fg_attention_map` but uses the
    fine-grained token taxonomy from :mod:`matformer.utils.smiles_tokens`
    instead of functional groups.

    When ``entry["attn_gradcam"]`` is present it is used in place of
    ``entry["attn_weights"]``: the GradCAM-sharpened map weights each patch
    by how much that memory position drove the predicted sequence, giving
    sharper sub-patch localisation.  Falls back to plain ``attn_weights``
    (with GradCAM sub-patch weighting when ``gradcam`` is also present).

    Parameters
    ----------
    results : list of dict
        Entries from ``TestSmilesLogger.results``.
    patch_size : int
        Number of raw spectrum points per encoder patch.
    wavenumbers : np.ndarray, optional
        Wavenumber values for the x-axis.

    Returns
    -------
    Figure or None
    """
    from collections import defaultdict
    from matformer.utils.smiles_tokens import (
        classify_smiles_positions,
        SMILES_TOKEN_CATEGORIES,
        _CAT_TO_IDX,
    )

    cat_accumulator: dict[str, list[np.ndarray]] = defaultdict(list)
    n_correct_with_attn = 0

    for entry in results:
        # Prefer attn_gradcam (sharpened); fall back to attn_weights
        raw_attn = entry.get("attn_gradcam")
        if raw_attn is None:
            raw_attn = entry.get("attn_weights")
        if raw_attn is None:
            continue
        pred_smiles = entry["preds"][0]
        if pred_smiles != entry["target"]:
            continue

        n_correct_with_attn += 1
        attn = raw_attn
        if hasattr(attn, "numpy"):
            attn = attn.numpy()

        gradcam = entry.get("gradcam")  # only used when attn_gradcam absent
        seq_len, num_patches = attn.shape
        cur_spectra_len = num_patches * patch_size

        pos_to_cat = classify_smiles_positions(pred_smiles)

        # Collect token positions per category
        cat_positions: dict[str, list[int]] = defaultdict(list)
        for char_pos, cat in pos_to_cat.items():
            if char_pos < seq_len:
                cat_positions[cat].append(char_pos)

        for cat, positions in cat_positions.items():
            if not positions:
                continue
            cat_patch_attn = attn[positions].mean(axis=0)  # [num_patches]

            full_res = np.zeros(cur_spectra_len)
            for p in range(num_patches):
                start = p * patch_size
                end = min(start + patch_size, cur_spectra_len)
                actual_len = end - start

                # Sub-patch weighting: use gradcam only when not already using attn_gradcam
                use_gc = gradcam if entry.get("attn_gradcam") is None else None
                if use_gc is not None and use_gc.size >= end:
                    within = np.abs(use_gc[start:end]).astype(float)
                    total = within.sum()
                    within = within / total if total > 0 else np.ones(actual_len) / actual_len
                else:
                    within = np.ones(actual_len) / actual_len

                full_res[start:end] = cat_patch_attn[p] * within

            cat_accumulator[cat].append(full_res)

    if not cat_accumulator:
        return None

    # Sort by SMILES_TOKEN_CATEGORIES order, then by count descending for unlisted cats
    present = set(cat_accumulator.keys())
    ordered = [c for c in SMILES_TOKEN_CATEGORIES if c in present]
    # Any categories not in the canonical list (shouldn't happen, but be safe)
    extras = sorted(present - set(ordered), key=lambda c: -len(cat_accumulator[c]))
    cat_names = ordered + extras

    avg_profiles = np.stack(
        [np.mean(cat_accumulator[name], axis=0) for name in cat_names]
    )  # [num_cats, spectra_len]

    row_maxes = avg_profiles.max(axis=1, keepdims=True)
    row_maxes = np.where(row_maxes > 0, row_maxes, 1.0)
    avg_profiles = avg_profiles / row_maxes

    count_labels = [f"{name}  (n={len(cat_accumulator[name])})" for name in cat_names]
    x = wavenumbers if wavenumbers is not None else np.arange(avg_profiles.shape[1])
    x_label = 'Wavenumber (cm⁻¹)' if wavenumbers is not None else 'Spectrum Point Index'
    attn_src = "Attention GradCAM" if any(
        e.get("attn_gradcam") is not None for e in results
    ) else "Cross-Attention"

    fig, ax = plt.subplots(figsize=(14, max(3, len(cat_names) * 0.45 + 2.0)))
    im = ax.imshow(
        avg_profiles,
        aspect='auto',
        cmap='hot_r',
        extent=[float(x[0]), float(x[-1]), len(cat_names) - 0.5, -0.5],
        interpolation='nearest',
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_yticks(range(len(cat_names)))
    ax.set_yticklabels(count_labels, fontsize=8)
    ax.set_xlabel(x_label)
    ax.set_title(
        f'Aggregate Token-Type {attn_src}  |  '
        f'{n_correct_with_attn} correct predictions with stored weights',
        fontsize=10,
    )
    plt.colorbar(im, ax=ax, shrink=0.5, label='Normalised mean attention')
    plt.tight_layout()
    return fig