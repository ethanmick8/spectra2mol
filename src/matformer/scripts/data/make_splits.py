"""Build a molecule-grouped split manifest for one spectra parquet.

A manifest assigns every row of the source parquet to train / val / test / excluded,
grouping rows by molecular identity (``utils.chem_identity``) so one molecule never spans
two splits. ``SmilesDataModule(split_manifest=...)`` consumes it; the parquet itself is
never modified.

Schemes
  random    groups = molecules, shuffled with --seed and filled to --fractions
  scaffold  groups = Bemis–Murcko scaffolds, largest first into train, then val, test
            (deterministic; acyclic molecules share the '' scaffold and land in train)

Exclusion (rows are kept in the manifest with split='excluded' and a reason):
  invalid      SMILES does not parse / standardise
  flag         row's 'flag' column is in --exclude-flag
  overlap:<n>  molecule appears in any split of manifest <n> (--exclude, repeatable);
               used to remove every NIST molecule from the pretraining corpora
  duplicate    another spectrum of the same molecule was kept (--multi-spectra first)

Outputs (in --out-dir):
  <name>.parquet   row_idx, smiles, key, group, split, reason — read by the data module
  <name>.csv       the same, human-readable (one line per source row: which SMILES went where)
  <name>.json      counts flow, settings, source file stats (ESI data-flow table)

Example (on the cluster, data on the PVC):
  python -m matformer.scripts.data.make_splits \\
      --data /app/data/smiles_ir/IR_exp_data_filtered_v2.parquet --name nist_random \\
      --out-dir /app/data/smiles_ir/splits
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from matformer.utils.chem_identity import KEY_MODES, molecule_key, murcko_scaffold

SPLITS = ("train", "val", "test")


def _keys_chunk(args):
    smiles, mode, want_scaffold = args
    keys = [molecule_key(s, mode) for s in smiles]
    scaffolds = [murcko_scaffold(s) if k is not None else None
                 for s, k in zip(smiles, keys)] if want_scaffold else None
    return keys, scaffolds


def compute_keys(smiles, mode, want_scaffold, workers):
    smiles = list(smiles)
    if workers <= 1 or len(smiles) < 20_000:
        return _keys_chunk((smiles, mode, want_scaffold))
    step = -(-len(smiles) // (workers * 8))
    chunks = [(smiles[i:i + step], mode, want_scaffold) for i in range(0, len(smiles), step)]
    keys, scaffolds = [], [] if want_scaffold else None
    with ProcessPoolExecutor(workers) as ex:
        for k, sc in ex.map(_keys_chunk, chunks):
            keys.extend(k)
            if want_scaffold:
                scaffolds.extend(sc)
    return keys, scaffolds


def assign_groups(group_sizes: pd.Series, fractions, scheme: str, seed: int) -> dict:
    """Map group -> split, filling train/val/test to the molecule fractions in order."""
    if scheme == "random":
        order = group_sizes.index.to_numpy()
        np.random.default_rng(seed).shuffle(order)
    else:  # scaffold: largest groups first, ties broken by group name for determinism
        order = (group_sizes.rename("n").reset_index()
                 .sort_values(["n", "group"], ascending=[False, True])["group"].to_numpy())
    total = int(group_sizes.sum())
    bounds = np.cumsum(fractions)[:-1] * total
    out, filled, split_i = {}, 0, 0
    for g in order:
        while split_i < len(bounds) and filled >= bounds[split_i]:
            split_i += 1
        out[g] = SPLITS[split_i]
        filled += int(group_sizes[g])
    return out


def build_manifest(df: pd.DataFrame, *, scheme, fractions, seed, key_mode, exclude_keys,
                   exclude_flags, multi_spectra, workers):
    m = pd.DataFrame({"row_idx": np.arange(len(df)), "smiles": df["smiles"].to_numpy()})
    keys, scaffolds = compute_keys(m["smiles"], key_mode, scheme == "scaffold", workers)
    m["key"] = keys
    m["group"] = scaffolds if scheme == "scaffold" else m["key"]
    m["split"] = None
    m["reason"] = None

    def exclude(mask, reason):
        mask = mask & m["split"].isna()
        m.loc[mask, "split"] = "excluded"
        m.loc[mask, "reason"] = reason

    exclude(m["key"].isna(), "invalid")
    if exclude_flags and "flag" in df.columns:
        exclude(df["flag"].isin(exclude_flags).to_numpy(), "flag")
    for name, keys_set in exclude_keys.items():
        exclude(m["key"].isin(keys_set), f"overlap:{name}")
    if multi_spectra == "first":
        exclude(m.duplicated("key", keep="first") & m["key"].notna(), "duplicate")

    live = m["split"].isna()
    if scheme == "scaffold":
        # molecules per scaffold group (count each molecule once, even with several spectra)
        sizes = m.loc[live].drop_duplicates("key").groupby("group").size()
    else:
        sizes = m.loc[live].groupby("group")["key"].nunique()
    sizes.index.name = "group"
    mapping = assign_groups(sizes, fractions, scheme, seed)
    m.loc[live, "split"] = m.loc[live, "group"].map(mapping)
    return m


def summarize(m: pd.DataFrame) -> dict:
    kept = m[m["split"] != "excluded"]
    flow = {
        "rows": int(len(m)),
        "unique_molecules": int(m["key"].nunique()),
        "excluded_rows_by_reason": {str(k): int(v) for k, v in
                                    m.loc[m["split"] == "excluded", "reason"].value_counts().items()},
        "rows_by_split": {s: int((kept["split"] == s).sum()) for s in SPLITS},
        "molecules_by_split": {s: int(kept.loc[kept["split"] == s, "key"].nunique()) for s in SPLITS},
        "groups_by_split": {s: int(kept.loc[kept["split"] == s, "group"].nunique()) for s in SPLITS},
    }
    # invariant: no molecule in more than one split
    per_key = kept.groupby("key")["split"].nunique()
    assert (per_key <= 1).all(), "a molecule spans several splits"
    return flow


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="source parquet (must have a 'smiles' column)")
    p.add_argument("--name", required=True, help="manifest name, e.g. nist_random")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--scheme", choices=("random", "scaffold"), default="random")
    p.add_argument("--fractions", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--key-mode", choices=KEY_MODES, default="inchikey_nostereo")
    p.add_argument("--exclude", action="append", default=[],
                   help="manifest parquet whose molecules (all splits) are removed from this one")
    p.add_argument("--exclude-flag", type=int, action="append", default=[],
                   help="drop rows whose 'flag' column has this value")
    p.add_argument("--multi-spectra", choices=("first", "all"), default="first",
                   help="several spectra of one molecule: keep the first row, or keep all (same split)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = p.parse_args(argv)
    if abs(sum(args.fractions) - 1.0) > 1e-6:
        p.error("--fractions must sum to 1")

    cols = ["smiles"] + (["flag"] if args.exclude_flag else [])
    # ignore pandas metadata: only the named columns are needed, row order is what matters
    df = pq.read_table(args.data, columns=cols).to_pandas(ignore_metadata=True)
    exclude_keys = {}
    for path in args.exclude:
        other = pd.read_parquet(path, columns=["key", "split"])
        exclude_keys[os.path.splitext(os.path.basename(path))[0]] = set(
            other.loc[other["split"] != "excluded", "key"].dropna())

    m = build_manifest(df, scheme=args.scheme, fractions=args.fractions, seed=args.seed,
                       key_mode=args.key_mode, exclude_keys=exclude_keys,
                       exclude_flags=args.exclude_flag, multi_spectra=args.multi_spectra,
                       workers=args.workers)
    st = os.stat(args.data)
    summary = {
        "name": args.name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"path": args.data, "rows": int(len(df)), "size_bytes": st.st_size},
        "settings": {k: v for k, v in vars(args).items() if k not in ("out_dir", "workers")},
        "flow": summarize(m),
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, args.name)
    m.to_parquet(out + ".parquet", index=False)
    m.to_csv(out + ".csv", index=False)
    with open(out + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["flow"], indent=2))
    print(f"wrote {out}.parquet / .json")


if __name__ == "__main__":
    main()
