"""
SMILES token taxonomy — classify every character position in a SMILES string
into a fine-grained chemical/structural category.

Exports
-------
SMILES_TOKEN_CATEGORIES : list[str]
    Ordered list of category names (used as column labels).
_CAT_TO_IDX : dict[str, int]
    Reverse lookup from category name → index.
classify_smiles_positions(smiles) -> dict[int, str]
    Returns {char_pos: category_label} for every non-whitespace position.
"""

from __future__ import annotations

from typing import Dict

from rdkit import Chem

from .plotting import _smiles_atom_spans

# ---------------------------------------------------------------------------
# Category definitions — order matters (used as axis labels downstream)
# ---------------------------------------------------------------------------

SMILES_TOKEN_CATEGORIES: list[str] = [
    # Structural / connectivity markers
    "branch_open",      # (
    "branch_close",     # )
    "ring_closure",     # digit or %dd
    "double_bond",      # =
    "triple_bond",      # #
    "aromatic_bond",    # :
    "stereo",           # @ / @@, /, \
    # Atom categories — carbon
    "C_aromatic",       # aromatic c
    "C_ring",           # aliphatic C inside a ring
    "C_chain",          # aliphatic C not in a ring
    # Atom categories — nitrogen
    "N_aromatic",
    "N_ring",
    "N_chain",
    # Atom categories — oxygen
    "O_ring",
    "O_chain",
    # Atom categories — sulfur
    "S_ring",
    "S_chain",
    # Halogens (always "chain"-like)
    "F",
    "Cl",
    "Br",
    "I",
    # Everything else
    "P",
    "other_atom",       # any other atomic symbol
    "other",            # any non-atom, non-structural character
]

_CAT_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(SMILES_TOKEN_CATEGORIES)}

# Characters that encode structural features (not atoms)
_STRUCTURAL_CHARS: frozenset[str] = frozenset("()=#:/\\@0123456789%")


def classify_smiles_positions(smiles: str) -> Dict[int, str]:
    """
    Classify every character position in ``smiles``.

    Uses RDKit to parse the molecule and determine ring membership / aromaticity
    for each atom.  Falls back to string-only heuristics for invalid SMILES.

    Returns
    -------
    dict[int, str]
        ``{char_index: category_label}`` for every position in ``smiles``.
        Whitespace positions are included as ``"other"``.
    """
    result: Dict[int, str] = {}

    # --- Pass 1: structural (non-atom) characters ---
    i = 0
    n = len(smiles)
    while i < n:
        c = smiles[i]
        if c == '(':
            result[i] = "branch_open";  i += 1
        elif c == ')':
            result[i] = "branch_close"; i += 1
        elif c == '=':
            result[i] = "double_bond";  i += 1
        elif c == '#':
            result[i] = "triple_bond";  i += 1
        elif c == ':':
            result[i] = "aromatic_bond"; i += 1
        elif c in '@/\\':
            result[i] = "stereo";       i += 1
            # @@ is two chars but both map to stereo
            if c == '@' and i < n and smiles[i] == '@':
                result[i] = "stereo";   i += 1
        elif c == '%':
            # %dd ring closure — three chars
            for j in range(i, min(i + 3, n)):
                result[j] = "ring_closure"
            i += 3
        elif c.isdigit():
            result[i] = "ring_closure"; i += 1
        else:
            # leave for atom pass
            i += 1

    # --- Pass 2: atom characters (using _smiles_atom_spans) ---
    atom_spans = _smiles_atom_spans(smiles)   # {atom_idx: (start, end)}

    # Try RDKit for ring/aromaticity info
    mol = Chem.MolFromSmiles(smiles)
    ring_info = mol.GetRingInfo() if mol is not None else None

    for atom_idx, (start, end) in atom_spans.items():
        # Determine base category from atom properties
        if mol is not None and atom_idx < mol.GetNumAtoms():
            atom = mol.GetAtomWithIdx(atom_idx)
            sym = atom.GetSymbol()
            is_arom = atom.GetIsAromatic()
            in_ring = (ring_info.NumAtomRings(atom_idx) > 0) if ring_info else False
            cat = _atom_category(sym, is_arom, in_ring)
        else:
            # Fallback: guess from character
            raw = smiles[start:end].strip('[]')
            cat = _atom_category_from_string(raw)

        for pos in range(start, end):
            result[pos] = cat

    # --- Fill any remaining positions as "other" ---
    for pos in range(n):
        if pos not in result:
            result[pos] = "other"

    return result


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _atom_category(symbol: str, is_aromatic: bool, in_ring: bool) -> str:
    if symbol == 'C':
        if is_aromatic:
            return "C_aromatic"
        return "C_ring" if in_ring else "C_chain"
    if symbol == 'N':
        if is_aromatic:
            return "N_aromatic"
        return "N_ring" if in_ring else "N_chain"
    if symbol == 'O':
        return "O_ring" if in_ring else "O_chain"
    if symbol == 'S':
        return "S_ring" if in_ring else "S_chain"
    if symbol == 'F':
        return "F"
    if symbol == 'Cl':
        return "Cl"
    if symbol == 'Br':
        return "Br"
    if symbol == 'I':
        return "I"
    if symbol == 'P':
        return "P"
    return "other_atom"


def _atom_category_from_string(raw: str) -> str:
    """Heuristic fallback when RDKit parsing failed."""
    # strip isotope prefix digits and charge/H suffixes
    import re
    sym_match = re.match(r'[A-Za-z]+', raw.lstrip('0123456789'))
    if not sym_match:
        return "other_atom"
    sym = sym_match.group()
    # aromatic atoms are lowercase
    if sym[0].islower():
        elem = sym[0].upper()
        if elem == 'C':
            return "C_aromatic"
        if elem == 'N':
            return "N_aromatic"
        return "other_atom"
    return _atom_category(sym, False, False)
