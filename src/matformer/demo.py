"""A tiny synthetic data root for testing the installation (NOT a reproduction of any result).

Writes, under <root>/data/smiles_ir/, the two parquet files and the split manifests the paper configs read, with
random spectra on the paper's 1,791-point grid and real small molecules (so tokenisation and the chemistry
evaluation run as in the paper):

    python -m matformer.demo --root /tmp/matformer_demo
    MATFORMER_ROOT=/tmp/matformer_demo WANDB_MODE=offline python -m matformer.paper run --arm full_cw01 \
        --seeds 1 --no-baselines --state /tmp/matformer_demo/state.json --extra $(python -m matformer.demo --overrides)

The models learn nothing from random spectra; the point is that every stage (pretraining, fine-tuning, beam
search, evaluation, table building) runs end to end on a CPU in minutes.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

GRID = np.linspace(400.0, 3982.0, 1791)
SMILES = [
    "CCO", "CCCO", "CCCCO", "CC(C)O", "CC(C)CO", "CCOC", "CCOCC", "CC(=O)C", "CCC(=O)C", "CC(=O)O", "CCC(=O)O",
    "CC(=O)OC", "CC(=O)OCC", "CCN", "CCCN", "CC(C)N", "CCNC", "CN(C)C", "CC#N", "CCC#N", "c1ccccc1", "Cc1ccccc1",
    "CCc1ccccc1", "Oc1ccccc1", "Nc1ccccc1", "Clc1ccccc1", "Brc1ccccc1", "Fc1ccccc1", "COc1ccccc1", "CC(=O)c1ccccc1",
    "O=Cc1ccccc1", "OC(=O)c1ccccc1", "c1ccncc1", "Cc1ccncc1", "c1ccoc1", "c1ccsc1", "C1CCCCC1", "CC1CCCCC1",
    "OC1CCCCC1", "O=C1CCCCC1", "C1CCOC1", "C1CCNCC1", "CCCCCC", "CCCCCCC", "CCCCCCCC", "CC=CC", "C=CC=C", "CC#CC",
    "CCS", "CSC", "CCSCC", "ClCCCl", "CCCl", "CCBr", "CCI", "OCCO", "NCCO", "OCC(O)CO", "CC(C)(C)O", "CC(C)C(=O)O",
    "CCOC(=O)C", "NC(=O)C", "CNC(=O)C", "CC(=O)N(C)C", "O=C(O)CC(=O)O", "c1ccc2ccccc2c1", "Cc1ccc(C)cc1",
    "Cc1cccc(C)c1", "Cc1ccccc1C", "Oc1ccc(O)cc1", "Nc1ccc(N)cc1", "O=[N+]([O-])c1ccccc1", "CC(C)Cc1ccccc1",
]


def make_root(root: str, n_exp: int = 48, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    d = os.path.join(root, "data", "smiles_ir")
    os.makedirs(os.path.join(d, "splits"), exist_ok=True)

    def spectra(smiles):
        # a few Gaussian bands at molecule-dependent positions, so spectra differ between molecules
        out = []
        for s in smiles:
            r = np.random.default_rng(abs(hash(s)) % 2**32)
            y = sum(r.uniform(0.2, 1) * np.exp(-0.5 * ((GRID - r.uniform(600, 3600)) / r.uniform(8, 40)) ** 2)
                    for _ in range(8))
            out.append((y + 0.01 * rng.random(len(GRID))).astype(np.float64).tolist())
        return out

    sim = pd.DataFrame({"smiles": SMILES, "flag": 0})
    sim["x"] = [GRID.tolist()] * len(sim)
    sim["y"] = spectra(sim["smiles"])
    exp = sim.sample(n=min(n_exp, len(sim)), random_state=seed).reset_index(drop=True)
    sim.to_parquet(os.path.join(d, "IR_sim_data_isolated.parquet"), index=False)
    exp.to_parquet(os.path.join(d, "IR_exp_data_filtered_v2.parquet"), index=False)
    py = [sys.executable, "-m", "matformer.scripts.data.make_splits", "--out-dir", os.path.join(d, "splits"),
          "--workers", "1"]
    subprocess.run([*py, "--data", os.path.join(d, "IR_exp_data_filtered_v2.parquet"), "--name", "nist_random"],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([*py, "--data", os.path.join(d, "IR_exp_data_filtered_v2.parquet"), "--name", "nist_scaffold",
                    "--scheme", "scaffold"], check=True, stdout=subprocess.DEVNULL)
    # the pretraining set shares molecules with the experimental one here (unlike the paper, where NIST
    # molecules are excluded); with 73 molecules an exclusion would leave too little to split
    subprocess.run([*py, "--data", os.path.join(d, "IR_sim_data_isolated.parquet"), "--name", "ibm_md_excl_nist",
                    "--fractions", "0.7", "0.15", "0.15"], check=True, stdout=subprocess.DEVNULL)


# small, CPU-friendly settings for the demo (the architecture and the stages stay those of the paper)
OVERRIDES = [
    "++trainer.max_epochs=2", "++trainer.precision=32", "++trainer.accelerator=cpu", "++trainer.devices=1",
    "++data.batch_size=8", "++data.n_cpus=0", "++data.use_cache=false", "++data.n_smiles_augments=1",
    "++model.d_model=64", "++model.num_heads=4", "++model.coca_latent_dim=32", "++model.testing_sample_num=3",
    "++model.val_greedy_max_samples=8", "++model.lr_warmup=5", "gpu_fraction=1.0", "project_name=smiles-demo",
    "++trainer.limit_test_batches=2",
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root")
    p.add_argument("--overrides", action="store_true", help="print the demo's Hydra overrides and exit")
    a = p.parse_args()
    if a.overrides:
        print(" ".join(OVERRIDES))
        return
    if not a.root:
        p.error("--root is required")
    make_root(a.root)
    print(f"synthetic data root: {a.root} (export MATFORMER_ROOT={a.root})")


if __name__ == "__main__":
    main()
