"""Build the data root the paper's configs read, from public sources and the released manifests.

    python -m matformer.scripts.data.prepare --root $MATFORMER_ROOT [--skip-nist] [--skip-ibm] [--ibm-workdir DIR]

Writes <root>/data/smiles_ir/:
  IR_exp_data_filtered_v2.parquet   NIST spectra, re-downloaded from the WebBook (fetch_nist_webbook.py), 3,994 rows
                                    in manifest order
  IR_sim_data_isolated.parquet      IBM-MD spectra from Zenodo 7928396 (fetch_ibm_md.py), 633,748 rows in manifest
                                    order (9.4 GB download)
  splits/{nist_random,nist_scaffold,ibm_md_excl_nist}.parquet
                                    the released split manifests (repository folder splits/). NIST entries whose
                                    spectrum the WebBook no longer serves are marked split=excluded,
                                    reason=unavailable (5 training molecules of the random split as of 2026-11-28;
                                    the validation and test sets of the random split are complete).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from . import fetch_ibm_md, fetch_nist_webbook

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SPLITS = os.path.join(REPO, "splits")
MANIFESTS = {"nist_random": "nist_random.csv", "nist_scaffold": "nist_scaffold.csv",
             "ibm_md_excl_nist": "ibm_md_excl_nist.csv.gz"}


def install_manifests(out_dir: str, unavailable: set[int] | None = None) -> None:
    """Release manifests -> <out_dir>/<name>.parquet (columns row_idx, smiles, split, reason)."""
    os.makedirs(out_dir, exist_ok=True)
    for name, f in MANIFESTS.items():
        m = pd.read_csv(os.path.join(SPLITS, f), keep_default_na=False, dtype={"smiles": str, "reason": str})
        if unavailable and name.startswith("nist"):
            hit = m["row_idx"].isin(unavailable) & (m["split"] != "excluded")
            m.loc[hit, "split"], m.loc[hit, "reason"] = "excluded", "unavailable"
            print(f"{name}: {int(hit.sum())} rows excluded (spectrum no longer on the WebBook)")
        m.to_parquet(os.path.join(out_dir, f"{name}.parquet"), index=False)
        print(f"wrote {out_dir}/{name}.parquet ({len(m):,} rows)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("MATFORMER_ROOT"), required=os.environ.get("MATFORMER_ROOT") is None)
    p.add_argument("--skip-nist", action="store_true")
    p.add_argument("--skip-ibm", action="store_true")
    p.add_argument("--ibm-workdir", help="where IRtoMol.zip is downloaded and unpacked (default <root>/raw/ibm_md)")
    p.add_argument("--delay", type=float, default=1.0, help="seconds between WebBook requests")
    a = p.parse_args(argv)
    data = os.path.join(a.root, "data", "smiles_ir")
    os.makedirs(data, exist_ok=True)

    unavailable: set[int] = set()
    if not a.skip_nist:
        out = os.path.join(data, "IR_exp_data_filtered_v2.parquet")
        fetch_nist_webbook.main(["fetch", "--manifest", os.path.join(SPLITS, "nist_webbook_manifest.csv"), "--out", out,
                                 "--cache", os.path.join(a.root, "raw", "nist_jcamp"), "--delay", str(a.delay)])
        df = pd.read_parquet(out)
        bad = df["y"].map(lambda y: not np.all(np.isfinite(np.asarray(y, dtype=float))))
        unavailable = set(df.loc[bad, "row_idx"].astype(int))
        if unavailable:  # keep the row (manifest order) with a zero spectrum; the manifests exclude it
            df.loc[bad, "y"] = pd.Series([[0.0] * len(fetch_nist_webbook.GRID)] * int(bad.sum()), index=df.index[bad])
            df.to_parquet(out, index=False)
    install_manifests(os.path.join(data, "splits"), unavailable)
    if not a.skip_ibm:
        work = a.ibm_workdir or os.path.join(a.root, "raw", "ibm_md")
        fetch_ibm_md.main(["--workdir", work, "--manifest", os.path.join(SPLITS, MANIFESTS["ibm_md_excl_nist"]),
                           "--out", os.path.join(data, "IR_sim_data_isolated.parquet")])


if __name__ == "__main__":
    main()
