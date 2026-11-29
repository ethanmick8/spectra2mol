import numpy as np
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional
from scipy.interpolate import interp1d
from rdkit import Chem
from rdkit.Chem import BRICS

def interpolate(spec: np.ndarray, x: np.ndarray, upscale_val: int) -> np.ndarray:
    """
    Interpolates a given spectrum 'spec' with 'x' coordinates to a new
    length 'upscale_val'.
    """
    # Create the interpolation function.
    interp = interp1d(x, spec, fill_value="extrapolate")
    
    # Create the new x-axis points for the upscaled spectrum
    new_x = np.arange(0, upscale_val, 1)
    
    # Generate and return the new spectrum
    new_spec = interp(new_x)
    return new_spec

def horizontal_shift_augment(spectrum: np.ndarray, n_augments: int = 2) -> List[np.ndarray]:
    """
    Creates augmented versions of a spectrum by downsampling with a shift
    and then interpolating back to the original size.
    """
    original_len = len(spectrum)
    augmented_specs = []
    
    for i in range(n_augments):
        # 1. Create the downsampled, "shifted" spectrum slice
        spec_shifted = spectrum[i : (-n_augments + i) : n_augments]
        
        # 2. Get the *actual* length of this new slice
        downsampled_len = len(spec_shifted)
        
        # 3. Create x-coordinates that match the downsampled
        #    slice's length, mapping them to their original positions.
        current_x = np.linspace(0, original_len, downsampled_len)
        
        # 4. Interpolate this slice back to the original full length
        spec_interpolated = interpolate(spec_shifted, current_x, original_len)
        
        augmented_specs.append(spec_interpolated)

    return augmented_specs

SHIFT_VIEW = 100  # view codes: 0 original, 1..k Gaussian smoothing with sigmas[k-1], SHIFT_VIEW + i shift offset i


def spectral_view(spectrum: np.ndarray, view: int, sigmas) -> np.ndarray:
    """One spectral view of a min-max normalised spectrum, min-max normalised again.

    The views of the `combined` augmentation of Alberts et al. (2025): horizontal shift by resampling
    (offset 0 or 1 of horizontal_shift_augment with n_augments=2) or Gaussian smoothing.
    """
    from scipy.ndimage import gaussian_filter1d
    if view >= SHIFT_VIEW:
        out = horizontal_shift_augment(spectrum, n_augments=2)[view - SHIFT_VIEW]
    else:
        out = gaussian_filter1d(spectrum, sigmas[view - 1])
    out = np.asarray(out, dtype=np.float32)
    lo, hi = out.min(), out.max()
    return (out - lo) / (hi - lo if hi > lo else 1.0)


def smiles_augment(smiles: str, n_augments: int, seed: Optional[int] = None) -> List[str]:
    """n random (non-canonical) SMILES of the same molecule.

    With ``seed`` the output is deterministic per molecule (independent of call order);
    without it RDKit's global random state is used.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or n_augments <= 0:
        return []
    if seed is not None:
        return list(Chem.MolToRandomSmilesVect(mol, n_augments, randomSeed=int(seed) % (2**31 - 1)))
    return [Chem.MolToSmiles(mol, canonical=False, doRandom=True) for _ in range(n_augments)]


# ---------------------------------------------------------------------------
# Targeted augmentation — underrepresentation-aware selective oversampling
# ---------------------------------------------------------------------------

_FG_SMARTS_RAW: Dict[str, str] = {
    'benzene':         'c1ccccc1',
    'carboxylic_acid': '[CX3](=O)[OX2H1]',
    'ester':           '[CX3](=O)[OX2][CX4]',
    'ether':           '[CX4][OX2][CX4]',
    'amide':           '[CX3](=O)[NX3]',
    'lactam':          '[CX3;r](=O)[NX3;r]',
    'alcohol':         '[OX2H1][CX4]',
    'aldehyde':        '[CX3H1](=O)',
    'ketone':          '[CX3H0;!R](=O)',
    'halogen':         '[#6][F,Cl,Br,I]',
    'aromatic_ring':   'a1aaaaa1',
    'n_heterocycle':   '[#7;a]',
    'aliphatic_chain': '[CX4H2;!r][CX4H2;!r][CX4H2;!r]',
    'nitro':           '[N+](=O)[O-]',
    'sulfone':         '[SX4](=O)(=O)',
    'alkyne':          '[CX2]#[CX2]',
    'primary_amine':   '[NX3H2;!$(NC=O)]',
    'sulfonamide':     '[SX4](=O)(=O)[NX3]',
    'imine':           '[CX3]=[NX2;!R]',
    'thioether':       '[#16X2;!$(S=O)][#6]',
}

# Compile at import time; silently drop patterns that fail to parse.
_FG_PATTERNS: Dict[str, Any] = {}
for _name, _sma in _FG_SMARTS_RAW.items():
    _pat = Chem.MolFromSmarts(_sma)
    if _pat is not None:
        _FG_PATTERNS[_name] = _pat


def _fg_keys(smiles: str) -> List[str]:
    """Return list of functional group names matched in *smiles*."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    return [name for name, pat in _FG_PATTERNS.items() if mol.HasSubstructMatch(pat)]


def _brics_keys(smiles: str) -> List[str]:
    """Return canonicalized BRICS fragment SMILES for *smiles*."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    try:
        frags = BRICS.BRICSDecompose(mol)
        keys = []
        for f in frags:
            canon = Chem.CanonSmiles(f)
            if canon:
                keys.append(canon)
        return keys
    except Exception:
        return []


def compute_targeted_aug_counts(
    smiles_list: List[str],
    mode: str = 'fg',
    max_augments: int = 4,
    target_percentile: float = 0.5,
    n_workers: int = 8,
) -> np.ndarray:
    """Compute per-sample augmentation counts based on fragment underrepresentation.

    For each molecule the function finds its rarest fragment/FG key and
    compares that fragment's training-set frequency against the
    ``target_percentile``-th percentile of the overall frequency distribution.
    Molecules below target receive additional augmented copies scaled by how
    far below target their rarest fragment sits.

    Args:
        smiles_list:       Training SMILES strings.
        mode:              ``'fg'`` (functional group SMARTS), ``'brics'``
                           (BRICS fragment SMILES), or ``'both'``.
        max_augments:      Hard cap on augmented copies per sample.
        target_percentile: Frequency percentile to equalise toward (0–1).
                           0.5 → bring all fragments toward the median count.
        n_workers:         Thread workers for parallel key extraction.

    Returns:
        ``int`` array of shape ``[len(smiles_list)]`` with per-sample counts.
    """
    n = len(smiles_list)

    def _get_keys(smi: str) -> List[str]:
        if mode == 'fg':
            return _fg_keys(smi)
        if mode == 'brics':
            return [f'brics:{k}' for k in _brics_keys(smi)]
        # both
        return _fg_keys(smi) + [f'brics:{k}' for k in _brics_keys(smi)]

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        mol_keys: List[List[str]] = list(ex.map(_get_keys, smiles_list))

    # Fragment frequency: number of distinct molecules that contain each key.
    freq: Counter = Counter()
    for keys in mol_keys:
        freq.update(set(keys))

    if not freq:
        return np.zeros(n, dtype=int)

    freq_values = np.array(list(freq.values()), dtype=float)

    # Use only shared fragments (freq > 1) for the target baseline.
    # With BRICS the majority of fragments are singletons (unique to one
    # molecule), which collapses the raw median to 1 and makes the strict-<
    # condition always False.  Excluding singletons gives a meaningful target.
    shared_freqs = freq_values[freq_values > 1]
    if len(shared_freqs) == 0:
        return np.zeros(n, dtype=int)

    target_freq = max(2.0, float(np.percentile(shared_freqs, target_percentile * 100.0)))

    aug_counts = np.zeros(n, dtype=int)
    for i, keys in enumerate(mol_keys):
        if not keys:
            continue
        # Only look at shared keys when deciding underrepresentation.
        shared = [freq[k] for k in keys if freq[k] > 1]
        if not shared:
            # All fragments unique to this molecule — maximally underrepresented.
            aug_counts[i] = max_augments
            continue
        mol_min_freq = min(shared)
        if mol_min_freq < target_freq:
            multiplier = (target_freq / mol_min_freq) - 1.0
            aug_counts[i] = min(max_augments, max(1, int(round(multiplier))))

    return aug_counts
