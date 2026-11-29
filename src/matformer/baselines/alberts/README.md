# Baselines: Alberts et al. 2024 and 2025 on our splits

Both published models are retrained with their authors' code on our splits and scored with our evaluator
(`score.py` → `matformer.evaluation.metrics`). The jobs are listed in `matformer.paper.registry.BASELINES`
and run with `python -m matformer.paper run --arm alberts2025 ...` like the other jobs. All paths below are
the defaults of the scripts (`/app/data/...`, our cluster layout); each script takes them as options.

## Environments (one-off)

**Alberts et al. 2025, MultimodalAnalytical** (`run_mma.py`, venv `/app/data/envs/mma`):

```bash
git clone https://github.com/rxn4chemistry/MultimodalAnalytical /app/data/envs/mma_src
cd /app/data/envs/mma_src && git checkout d0a91178a55a87593f303f311895e8135bc8f31b
git apply /path/to/matformer/baselines/alberts/mma_test_max.patch   # test-set size from $MMA_TEST_MAX
uv venv /app/data/envs/mma --python 3.10 && VIRTUAL_ENV=/app/data/envs/mma uv pip install -e .
```

The patch only makes the size of their randomly sampled test set configurable (`MMA_TEST_MAX`; they sample
10,000 spectra, we test on all of them with `--test-max 0`).

**Alberts et al. 2024, rxn-ir-to-structure** (`run_pipeline.py`, OpenNMT-py in `/app/data/envs/onmt304`):

```bash
pip install --target /app/data/envs/onmt304 OpenNMT-py==3.0.4
```

The model and optimiser settings are their `templates/transformer_template.yaml`
(rxn4chemistry/rxn-ir-to-structure at 5c1267ca397aad31d28d146e688aaad79598d554), copied into
`run_pipeline.py`; their data preparation is replaced by `export_onmt.py` on our splits.

## Data

```bash
# Alberts 2025: our IBM-MD split (validation subsampled to 4,096, as their trainer greedy-decodes it every epoch)
python -m matformer.baselines.alberts.export_mma --data $D/IR_sim_data_isolated.parquet \
    --manifest $D/splits/ibm_md_excl_nist.parquet --out /app/data/outputs/mma/data/full --val-limit 4096
python -m matformer.baselines.alberts.export_mma --data $D/IR_exp_data_filtered_v2.parquet \
    --manifest $D/splits/nist_random.parquet --out /app/data/outputs/mma/data/nist
python -m matformer.baselines.alberts.export_mma --data $D/IR_exp_data_filtered_v2.parquet \
    --manifest $D/splits/nist_scaffold.parquet --out /app/data/outputs/mma/data/nist_scaffold
# their pseudo-experimental spectra (augmentation of their protocol), Zenodo 15116374
curl -L -o pseudo_experimental.zip "https://zenodo.org/records/15116374/files/pseudo_experimental.zip?download=1"
unzip pseudo_experimental.zip -d /app/data/outputs/mma/zenodo/
```

`run_mma.py` restricts the pseudo-experimental spectra to our training molecules
(`/app/data/outputs/mma/data/full_pseudo.parquet`, also read by the `theiraug_pretrain` variant of our model).
`run_pipeline.py` exports its own data (`export_onmt.py`).

## Jobs (as in the paper)

| registry job | command |
|---|---|
| `alberts2025:s1` | `run_mma --tag full` (their default test: random 10,000 IBM-MD test spectra) |
| `alberts2025:s{2,3}` | `run_mma --tag full --seed {s} --test-max 0` |
| `alberts2025_ouraug:s{1,2,3}` | `run_mma --tag full --aug ours --seed {s} --test-max 0` |
| `alberts2025_scaffold:s1` | `run_mma --tag full --nist-tag nist_scaffold` |
| `alberts2024:s1` | `run_pipeline --variant noformula --reselect-top1` |
| `alberts2024_formula:s1` | `run_pipeline --variant formula --reselect-top1` |

Outputs (per-sample predictions `predictions-<split>-b10.parquet`, metrics, logs) go to
`/app/data/outputs/{mma/results,alberts}/...`; `paper/ledger.csv` lists the files behind each table cell.
