"""Score OpenNMT n-best output both ways: Alberts et al.'s metric and ours.

Theirs (rxn-ir-to-structure `scripts/score.py`): RDKit canonical SMILES (stereo kept) string
match; invalid beams dropped, duplicates kept; Top-k = target among the first k remaining
beams. Results are stored in a dict keyed by the canonical target, so repeated test molecules
collapse to one entry (the last one wins) -- reported as `theirs_as_coded`, and per sample
(`theirs_per_sample`).

Ours: Top-k over the first k *unique valid* molecules (standardised InChIKey without stereo,
`matformer.utils.chem_identity.molecule_key`), every test sample counted. With --beams-used
the n-best list is cut to its first m beams to approximate a narrower beam.

    python -m matformer.baselines.alberts.score --tgt tgt-test.txt --pred pred.txt --n-best 50 \
        [--beams-used 10] [--out metrics.json] [--parquet preds.parquet]
"""
import argparse
import json

import pandas as pd
from rdkit import Chem, RDLogger

from matformer.utils.chem_identity import molecule_key

KS = (1, 5, 10)


def _canon(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol)


def theirs(tgt: str, beams: list) -> dict:
    preds = [c for c in map(_canon, beams) if c is not None]
    return {k: int(tgt in preds[:k]) for k in KS}


def ours(tgt_key, beams: list) -> tuple:
    seen = []
    for b in beams:
        k = molecule_key(b)
        if k is not None and k not in seen:
            seen.append(k)
    return {k: int(tgt_key in seen[:k]) for k in KS}, len(seen)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tgt", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--n-best", type=int, required=True)
    p.add_argument("--beams-used", type=int)
    p.add_argument("--out")
    p.add_argument("--parquet")
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    tgts = [l.strip().replace(" ", "") for l in open(args.tgt)]
    preds = [l.strip().replace(" ", "") for l in open(args.pred)]
    if len(preds) != len(tgts) * args.n_best:
        raise ValueError(f"{len(preds)} predictions for {len(tgts)} targets x {args.n_best}")
    m = args.beams_used or args.n_best
    keyed, per_sample, our_hits, n_unique = {}, [], [], []
    for i, t in enumerate(tgts):
        beams = preds[i * args.n_best:(i + 1) * args.n_best][:m]
        tc = _canon(t)
        th = theirs(tc, beams)
        keyed[tc] = th
        per_sample.append(th)
        oh, nu = ours(molecule_key(t), beams)
        our_hits.append(oh)
        n_unique.append(nu)
    pct = lambda rows: {f"top{k}": 100 * sum(r[k] for r in rows) / len(rows) for k in KS}
    metrics = {
        "n_samples": len(tgts), "n_unique_targets": len(keyed), "beams_used": m,
        "theirs_as_coded": pct(list(keyed.values())),
        "theirs_per_sample": pct(per_sample),
        "ours_unique_valid": pct(our_hits),
        "mean_unique_valid_in_beam": sum(n_unique) / len(n_unique),
    }
    print(json.dumps(metrics, indent=1))
    if args.out:
        json.dump(metrics, open(args.out, "w"), indent=1)
    if args.parquet:
        pd.DataFrame({"index": range(len(tgts)), "target": tgts,
                      "preds": [preds[i * args.n_best:(i + 1) * args.n_best] for i in range(len(tgts))]}
                     ).to_parquet(args.parquet, index=False)


if __name__ == "__main__":
    main()
