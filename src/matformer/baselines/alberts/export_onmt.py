"""Export our data + split manifests to the OpenNMT text format of Alberts et al. (ref. 5).

Featurisation follows rxn-ir-to-structure `scripts/prepare_data.py` (vendored below): the
spectrum is linearly interpolated onto 400 points over 400-3980 cm-1 ("full" window), scaled
to its maximum and binned to integers 0-99, one token each; the source is the tokenised
molecular formula, " | ", then the spectrum tokens (or the spectrum only with --no-formula);
the target is the regex-tokenised SMILES. Train-set augmentation uses their options
(N/A | smooth | shift_horizontal | all); val/test are never augmented.

Splits come from our manifests (molecule-grouped, NIST excluded from IBM-MD), not their
row-level random split, so both models see identical train/val/test molecules.

    python -m matformer.baselines.alberts.export_onmt --data <parquet> --manifest <parquet> \
        --out <dir> [--no-formula] [--augmentation all]
"""
import argparse
import os

import numpy as np
import pandas as pd
import regex as re
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from scipy import interpolate
from scipy.ndimage import gaussian_filter1d

WINDOW = np.linspace(400, 3980, 400)  # their get_window("full", 400, "400")


def split_smiles(smile: str) -> str:
    pattern = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
    tokens = re.compile(pattern).findall(smile)
    if smile != "".join(tokens):
        raise ValueError(f"tokenised SMILES does not match the original: {smile}")
    return " ".join(tokens)


def split_formula(formula: str) -> str:
    segments = re.findall(r"[A-Z][a-z]*\d*", formula)
    parts = [a for seg in segments for a in re.split(r"(\d+)", seg) if a]
    if "".join(parts) != formula:
        raise ValueError(f"tokenised formula does not match the original: {formula}")
    return " ".join(parts) + " | "


def formula_tokens(form: str, smiles: str) -> str:
    """Tokenised dataset formula; malformed NIST entries ("C 6 H 8 N 2 S - x H 2 O", "C 4h 6 N 2 O")
    fall back to the formula computed from the SMILES."""
    try:
        return split_formula(form.replace(" ", ""))  # NIST: "C 5 H 4 Cl N O"
    except ValueError:
        return split_formula(CalcMolFormula(Chem.MolFromSmiles(smiles)))


def norm_spectrum(spectrum: np.ndarray, bounds=(0, 99)) -> np.ndarray:
    return np.clip((spectrum / max(spectrum) * bounds[1]).astype(int), *bounds)


def interpolate_spectrum(y: np.ndarray, x: np.ndarray) -> list:
    return [norm_spectrum(interpolate.interp1d(x, y)(WINDOW))]


def augment_smooth(y, x, sigmas=(0.75, 1.25)) -> list:
    return [interpolate_spectrum(gaussian_filter1d(y, s), x)[0] for s in sigmas]


def augment_shift_horizontal(y, x) -> list:
    # as theirs: every other point, and the odd points placed on the even grid (a 2 cm-1 shift)
    set1, x1 = y[::2], x[::2]
    set2 = np.concatenate([y[1::2], set1[-1:]])[:len(x1)]
    return [interpolate_spectrum(set1, x1)[0], interpolate_spectrum(set2, x1)[0]]


AUGMENTATIONS = {
    "N/A": [interpolate_spectrum],
    "smooth": [interpolate_spectrum, augment_smooth],
    "shift_horizontal": [interpolate_spectrum, augment_shift_horizontal],
    "all": [interpolate_spectrum, augment_smooth, augment_shift_horizontal],
}


def export(df: pd.DataFrame, split: str, out: str, formula: bool, augmentation: str) -> int:
    augs = AUGMENTATIONS[augmentation if split == "train" else "N/A"]
    n = 0
    with open(os.path.join(out, f"src-{split}.txt"), "w") as fs, \
         open(os.path.join(out, f"tgt-{split}.txt"), "w") as ft:
        for x, y, smi, form in zip(df.x, df.y, df.smiles, df.molform):
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            prefix = formula_tokens(form, smi) if formula else ""
            tgt = split_smiles(smi)
            for aug in augs:
                for spec in aug(y, x):
                    fs.write(prefix + " ".join(spec.astype(str)) + "\n")
                    ft.write(tgt + "\n")
                    n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-formula", action="store_true")
    p.add_argument("--augmentation", default="N/A", choices=list(AUGMENTATIONS))
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N molecules per split")
    args = p.parse_args()
    df = pd.read_parquet(args.data, columns=["x", "y", "smiles", "molform"])
    m = pd.read_parquet(args.manifest, columns=["row_idx", "smiles", "split"])
    if len(m) != len(df) or not np.array_equal(m.row_idx.to_numpy(), np.arange(len(df))):
        raise ValueError("manifest does not match the data rows")
    os.makedirs(args.out, exist_ok=True)
    for split in ("train", "val", "test"):
        part = df[m.split.to_numpy() == split]
        part = part.head(args.limit) if args.limit else part
        n = export(part, split, args.out, not args.no_formula, args.augmentation)
        print(f"{split}: {len(part)} molecules -> {n} lines")


if __name__ == "__main__":
    main()
