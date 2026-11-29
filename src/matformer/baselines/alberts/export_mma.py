"""Export our splits in the format of Alberts et al. 2025 (MultimodalAnalytical, `splitting=given_splits`).

Writes `{train,validation,test}.parquet` with columns `smiles`, `molecular_formula` (unspaced, RDKit) and
`ir_spectra` (float32, the 1791-point 400-3982 cm^-1 grid both datasets already use). The training set
follows our data module exactly: manifest split, then `--train-fraction` of the unique training SMILES
sampled with `random_state=--split-seed`. Validation can be subsampled, since their trainer greedy-decodes
the whole validation set every epoch to select checkpoints.

    python -m matformer.baselines.alberts.export_mma --data ... --manifest ... --out DIR [--train-fraction 0.15]
"""
import argparse
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")


def formula(smiles):
    return CalcMolFormula(Chem.MolFromSmiles(smiles))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--train-fraction", type=float, default=1.0)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--val-limit", type=int, default=0, help="subsample validation to this many rows (0 = all)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pq.read_table(args.data, columns=["smiles", "y"]).to_pandas()
    m = pq.read_table(args.manifest, columns=["row_idx", "smiles", "split"]).to_pandas()
    assert len(m) == len(df) and (m.smiles.to_numpy() == df.smiles.to_numpy()).all(), "manifest mismatch"
    parts = {name: df[m.split.to_numpy() == name].reset_index(drop=True) for name in ("train", "val", "test")}
    if args.train_fraction < 1:  # same selection as data_modules/base.py
        mols = pd.Series(parts["train"].smiles.unique())
        keep = set(mols.sample(frac=args.train_fraction, random_state=args.split_seed))
        parts["train"] = parts["train"][parts["train"].smiles.isin(keep)].reset_index(drop=True)
    if args.val_limit and len(parts["val"]) > args.val_limit:
        parts["val"] = parts["val"].sample(n=args.val_limit, random_state=args.split_seed).reset_index(drop=True)

    for name, out in (("train", "train"), ("val", "validation"), ("test", "test")):
        d = parts[name]
        pd.DataFrame({
            "smiles": d.smiles,
            "molecular_formula": d.smiles.map(formula),
            "ir_spectra": [np.asarray(y, dtype=np.float32) for y in d.y],
        }).to_parquet(f"{args.out}/{out}.parquet")
        print(f"{out}: {len(d)} rows, {d.smiles.nunique()} molecules", flush=True)


if __name__ == "__main__":
    main()
