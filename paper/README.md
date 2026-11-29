# Reproducing the paper

Everything here is driven by `python -m matformer.paper` (source: `src/matformer/paper/`).

| file | what it is |
|---|---|
| `src/matformer/paper/registry.py` | every model arm, baseline and table cell of the article and the ESI, and which job's predictions each cell is computed from |
| `src/matformer/conf/{experiment,stage,variant}/` | one Hydra preset per model arm, training stage and data variant (`+experiment=<arm> +stage=<stage> [+variant=<v>]`) |
| `ledger.csv` | the experiment ledger: every job behind the reported numbers, with its W&B run id, checkpoint and per-sample predictions (320 rows) |
| `provenance/` | the raw records the ledger is built from: our run queue's state and event log, the beam-10 re-decode jobs, the screen runs |
| `tables_recomputed.md` | every table cell recomputed from the released predictions, next to the published value |

## Jobs

Per arm and seed: IBM-MD pretraining (`pre`) → full IBM-MD test (`ibm`) and NIST fine-tune (`ft`) → NIST test at beam
width 10 (`b10`, the paper's NIST numbers). NIST-only arms: `scratch` → `b10_scratch`. The ESI screens (reduced
budget) run only when selected. The baselines run their authors' code (`src/matformer/baselines/alberts/README.md`).

```bash
python -m matformer.paper list                                   # tables, arms, baselines
python -m matformer.paper plan --table table1_comparison         # the jobs and their exact commands
python -m matformer.paper run --table table1_comparison --backend local --slots 1          # one GPU workstation
python -m matformer.paper run --table table3_fusion --backend ray --address http://127.0.0.1:8265 \
    --slots 4 --gpu-fraction 0.25                                # a Ray cluster (kube/README.md)
python -m matformer.paper status
python -m matformer.paper tables --state paper_runs/state.json --outputs $MATFORMER_ROOT/data/outputs
```

The runner keeps its state in `paper_runs/state.json`; stop and restart it at will. A dependent job loads its
parent's best checkpoint by path (`ckpt_path=`), so tests never modify the run they evaluate.

Compute: an IBM-MD pretraining takes 10–23 h on a quarter of an A100 (ESI Table "Training budget"), a NIST
fine-tune under an hour; the three main tables need 44 / 72 / 132 jobs (`plan` counts them).

## Checking against the paper

`python -m matformer.paper tables --outputs <dir>` recomputes every cell with the paper's evaluator
(`matformer.evaluation.metrics`: distinct valid candidates, InChIKey without stereo) from per-sample predictions:
the released ones (`--ledger ledger.csv`, default; `<dir>` = the archived `outputs/` folder) or a reproduction's
(`--state`). The released predictions reproduce every published value; the cells marked in
`tables_recomputed.md`:

| where | recomputed | published | cause |
|---|---|---|---|
| Table 3, λ = 0, no fusion, NIST Top-1 | 40.8 ± 2.4 | 40.9 ± 2.3 | published from an earlier pass over the same runs |
| Table 3, λ = 0, no fMoE, Choquet, NIST Top-1 | 43.3 ± 1.3 | 43.2 ± 1.4 | same |
| ESI decoder screen (5 cells), depth screen (3 cells), position-encoding screen (1 cell) | ±0.1 | | rounding of the seed mean |

`tests/test_paper_tables.py` asserts that no cell differs by more than 0.1 (set `MATFORMER_PAPER_OUTPUTS`).

## Known deviations of a reproduction from our runs

- **NIST spectra.** The WebBook no longer serves the gas-phase spectrum of 5 of the 3,994 compounds (C15980151,
  C150254, C22325275, C71001, C693072; all in the training split of the random split, 2 in the scaffold test set);
  `scripts/data/prepare.py` excludes them. The other 3,989 are rebuilt to within 1.2 × 10⁻⁴ of each spectrum's
  maximum (median 0).
- **Formula arms.** Our formula-input IBM-MD pretrainings read a data cache built with formulas padded to 12
  tokens, although their logged configs say 16; the presets state 12 for every stage (`conf/experiment/*formula*`).
- **Alberts et al. 2025, their protocol, seed 1.** Its IBM-MD test is their default random 10,000 of the 31,679 test
  spectra; seeds 2 and 3 use all of them (Table 1 averages the three).
- **IBM-MD tests of our models** were logged to the pretraining run in our W&B project; the runner starts a new
  run for each test instead.
- **Beam-10 NIST tests** of our runs were re-decodes of the fine-tuned checkpoints with W&B disabled
  (`provenance/beam10_redecode_jobs.json`); the headline arm's were decoded on a workstation from the same
  checkpoints (`predictions_b10_workstation/` in the archive).
- **Screens** ran in the W&B project `smiles-revision-screen`; where a screen run was repeated, the ledger takes the
  latest finished run (the repeats gave identical results).
