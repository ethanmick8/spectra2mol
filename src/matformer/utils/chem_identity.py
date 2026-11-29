"""Single definition of molecular identity, used for splits, leakage checks and evaluation.

Every place that asks "are these the same molecule?" goes through this module so the
split, the pretraining-overlap exclusion and the accuracy metric agree.

Standardisation (``standardize``): parse → keep the largest organic fragment (drops
counter-ions / solvent) → neutralise charges where a neutral form exists. Tautomers are
not canonicalised explicitly; standard InChI already merges mobile-H tautomers.

Keys:
  ``inchikey``           standard InChIKey of the standardised molecule (stereo-aware)
  ``inchikey_nostereo``  InChIKey computed without stereo layers (IR cannot resolve
                         enantiomers; the primary accuracy key)
"""
from functools import lru_cache
from typing import Optional

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

KEY_MODES = ("inchikey", "inchikey_nostereo")

_chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_uncharger = rdMolStandardize.Uncharger()


def standardize(smiles: Optional[str]) -> Optional[Chem.Mol]:
    """Standardised RDKit molecule, or None if the SMILES does not parse."""
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = _uncharger.uncharge(_chooser.choose(mol))
    except Exception:
        return None
    return mol


def mol_key(mol: Optional[Chem.Mol], mode: str = "inchikey_nostereo") -> Optional[str]:
    if mol is None:
        return None
    if mode == "inchikey":
        key = Chem.MolToInchiKey(mol)
    elif mode == "inchikey_nostereo":
        key = Chem.MolToInchiKey(mol, options="-SNon")
    else:
        raise ValueError(f"unknown key mode {mode!r}; expected one of {KEY_MODES}")
    return key or None


@lru_cache(maxsize=1_000_000)
def molecule_key(smiles: Optional[str], mode: str = "inchikey_nostereo") -> Optional[str]:
    """Identity key of a SMILES string (None if invalid). Cached: beams repeat a lot."""
    return mol_key(standardize(smiles), mode)


def murcko_scaffold(smiles: Optional[str]) -> Optional[str]:
    """Canonical Bemis–Murcko scaffold SMILES ('' for acyclic molecules, None if invalid)."""
    mol = standardize(smiles)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return None
