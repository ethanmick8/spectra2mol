"""Download the IBM-MD simulated IR set (Alberts et al. 2024) and rebuild the parquet used in the paper.

Source: Zenodo record 7928396 (doi:10.5281/zenodo.7928396), file IRtoMol.zip (9.4 GB,
md5 a21bec2d4843d75583352b6a4a0c09dd), which contains IRtoMol/data/ir_data.pkl, a pandas
DataFrame with columns smiles, formula and spectra (1,791 points, 400-3,982 cm^-1). The download
step follows the authors' own script (MultimodalAnalytical, paper_replication/ir/scripts/
download_process_data.sh):

    curl -o synth_ir_data.zip "https://zenodo.org/records/7928396/files/IRtoMol.zip?download=1"
    unzip synth_ir_data.zip            # -> IRtoMol/data/ir_data.pkl

This script then writes the parquet our data module reads (smiles, molform, x, y, flag) in the row
order of the released split manifest (splits/ibm_md_excl_nist.csv.gz), so that
`split_manifest=ibm_md_excl_nist.parquet` assigns every spectrum to the same partition as in the
paper. Rows are matched by SMILES string; the k-th occurrence of a SMILES in the manifest takes the
k-th occurrence in the pickle.

Usage:
    python -m matformer.scripts.data.fetch_ibm_md --workdir data/raw_ibm \
        --manifest splits/ibm_md_excl_nist.csv.gz --out data/smiles_ir/IR_sim_data_isolated.parquet
    (--skip-download if IRtoMol/data/ir_data.pkl already exists in --workdir)
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://zenodo.org/records/7928396/files/IRtoMol.zip?download=1"
MD5 = "a21bec2d4843d75583352b6a4a0c09dd"
MEMBER = "IRtoMol/data/ir_data.pkl"
GRID = np.linspace(400.0, 3982.0, 1791)


def md5sum(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(workdir: Path) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    zpath = workdir / "IRtoMol.zip"
    pkl = workdir / MEMBER
    if pkl.exists():
        return pkl
    if not zpath.exists():
        subprocess.run(["curl", "-L", "-C", "-", "-o", str(zpath), URL], check=True)
    got = md5sum(zpath)
    if got != MD5:
        raise SystemExit(f"md5 mismatch for {zpath}: {got} != {MD5}")
    with zipfile.ZipFile(zpath) as z:  # only the spectra; the archive also holds model weights
        z.extract(MEMBER, workdir)
    zpath.unlink()
    return pkl


def build(pkl: Path, manifest: Path, out: Path) -> None:
    src = pd.read_pickle(pkl)
    print(f"{pkl}: {len(src):,} rows, columns {list(src.columns)}")
    man = pd.read_csv(manifest, usecols=["row_idx", "smiles", "split"]).sort_values("row_idx")

    positions: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(src["smiles"].tolist()):
        positions[s].append(i)
    seen: dict[str, int] = defaultdict(int)
    take, missing = [], []
    for s in man["smiles"].tolist():
        k = seen[s]
        seen[s] += 1
        if k < len(positions.get(s, ())):
            take.append(positions[s][k])
        else:
            missing.append(s)
    if missing:
        raise SystemExit(f"{len(missing)} manifest SMILES not found in {pkl.name}, e.g. {missing[:3]}")

    rows = src.iloc[take].reset_index(drop=True)
    df = pd.DataFrame({
        "smiles": rows["smiles"].values,
        "molform": rows["formula"].values,
        "y": [np.asarray(v, dtype=np.float32).tolist() for v in rows["spectra"]],
        "flag": 0,
    })
    df["x"] = [GRID.tolist()] * len(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"wrote {out}: {len(df):,} rows in manifest order "
          f"({(man['split'] != 'excluded').sum():,} used for train/val/test)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-download", action="store_true")
    a = p.parse_args(argv)
    pkl = a.workdir / MEMBER if a.skip_download else download(a.workdir)
    build(pkl, a.manifest, a.out)


if __name__ == "__main__":
    main()
