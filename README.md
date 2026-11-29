# matformer: formula-free structure elucidation from IR spectra

Code of the paper *Data Fusion and Contrastive Alignment for Unconstrained IR Molecular Structure Elucidation*: a spectral transformer that generates SMILES from an IR spectrum, with fuzzy (2-additive Choquet) fusion of
the encoder layers, fuzzy aggregation of mixture-of-experts decoder outputs (fMoE), contrastive spectrum–molecule
alignment and candidate re-ranking; pretrained on simulated IBM-MD spectra and fine-tuned on experimental NIST
spectra. The repository also contains the retrained baselines (Alberts et al. 2024, 2025), the data retrieval
scripts, the experiment ledger and the scripts that produce every table and figure.

## Install

```bash
uv sync --extra dev          # Python >= 3.10; CUDA 12.8 wheels of PyTorch (pyproject.toml, uv.lock)
pytest -m "not slow"         # unit tests (~2 min, CPU)
pytest -m slow               # end-to-end: pretrain -> fine-tune -> beam-10 test -> tables on synthetic data (~2 min, CPU)
```

The exact environment of the paper's runs is the Docker image (`Dockerfile`, pinned `requirements.txt`;
RDKit 2025.03.3, InChI 1.07.3).

## Try it (synthetic data, CPU, minutes)

```bash
python -m matformer.demo --root /tmp/mf_demo
MATFORMER_ROOT=/tmp/mf_demo WANDB_MODE=offline python -m matformer.paper run --arm full_cw01 --seeds 1 \
    --no-baselines --state /tmp/mf_demo/state.json --extra $(python -m matformer.demo --overrides)
```

This runs every stage of the paper's pipeline on random spectra of 73 small molecules with a tiny model; it tests the
installation and does not reproduce any result.

## Data

Set `MATFORMER_ROOT` to a directory with space for ~40 GB and build the data root from public sources:

```bash
export MATFORMER_ROOT=/data/matformer
python -m matformer.scripts.data.prepare          # NIST from the WebBook (~3 h, 1 request/s), IBM-MD from Zenodo (9.4 GB)
```

- **NIST** (experimental, 3,994 spectra): the WebBook (SRD 69) does not allow redistribution, so
  `scripts/data/fetch_nist_webbook.py` downloads each record listed in `splits/nist_webbook_manifest.csv` (WebBook ID,
  CAS, SMILES, split labels, fingerprint of the processed spectrum), converts it exactly as for the paper and checks
  it against the fingerprint. 5 records are no longer served (`paper/README.md`).
- **IBM-MD** (simulated, 633,748 spectra; Alberts et al. 2024): `scripts/data/fetch_ibm_md.py` downloads Zenodo
  record 7928396 (checksum verified) and writes the spectra in the row order of `splits/ibm_md_excl_nist.csv.gz`.
- **Splits** (`splits/`, see its README): molecule-grouped random and scaffold splits of NIST, and the IBM-MD split
  with every NIST molecule removed.

## Reproduce the paper

One Hydra preset per model (`src/matformer/conf/experiment/`), training stage (`stage/`) and data variant
(`variant/`); `python -m matformer.paper` lists, runs and checks the jobs behind every table:

```bash
python -m matformer.paper list
python -m matformer.paper plan --table table2_components               # exact commands
python -m matformer.paper run  --table table2_components --backend local    # or --backend ray (kube/README.md)
python -m matformer.paper tables --state paper_runs/state.json --outputs $MATFORMER_ROOT/data/outputs
```

A single job: `python -m matformer.main +experiment=full_cw01 +stage=pretrain seed=1 ray_address=local`.
`tests/test_paper_configs.py` checks that each preset resolves to the configuration of the corresponding run in the
paper (the original command lines are in `tests/fixtures/`). The experiment ledger (`paper/ledger.csv`) links every
reported number to its runs, checkpoints and per-sample predictions; `paper/README.md` describes the reproduction,
how to check it against the paper and the known deviations.

Checkpoints of the reported models and the per-sample predictions behind every table: \[archive DOI\].

## Layout

```
src/matformer/
  main.py                 entry point (Hydra; train / resume / fine_tune / test / predict_samples)
  conf/                   configs: model, data, trainer + experiment / stage / variant presets
  models/                 SmilesViT (transformer_vit.py) and BaseSmilesTransformer; components/: fusion.py (encoder
                          layer fusion), moe.py (fMoE), chimp.py (2-additive Choquet), attention, encoder, decoder
  data_modules/base.py    data loading, split manifests, augmentation, tokenisation
  inference/              beam search (generation.py), spectra from CSV files (sample_eval.py)
  evaluation/             the evaluator (metrics.py) and fragment analysis
  paper/                  registry, runner, ledger and table building (python -m matformer.paper)
  baselines/alberts/      Alberts et al. 2024 / 2025 on our splits (README.md)
  scripts/data/           data retrieval and preparation, split manifests
  scripts/eval/           evaluation, figures and analyses of the paper
  demo.py                 synthetic data for testing the installation
paper/                    ledger.csv, provenance of the runs, reproduction guide
splits/                   split and retrieval manifests
kube/                     Ray cluster configuration
tests/
```

## Run your own spectra

```bash
python -m matformer.main mode=predict_samples +experiment=full_cw01 ckpt_path=<checkpoint> ray_address=local \
    'samples.csv_paths=[spectrum1.csv,spectrum2.csv]' samples.transmittance=false
```

Each CSV holds wavenumber and absorbance (or transmittance with `samples.transmittance=true`); spectra are resampled
onto the training grid and the top candidates are logged with a figure per spectrum (`conf/samples/default.yaml`).

## Citation

\[to be added on publication\]
