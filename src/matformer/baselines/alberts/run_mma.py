"""Alberts et al. 2025 (ref. new benchmark; MultimodalAnalytical) on our splits, spectrum only.

Their 2025 recipe (`paper_replication/ir`: custom_model, pre-LN (their `post_layer_normalisation` flag is
passed to torch as `norm_first`), learned positions, GLU, patch 75 with interpolation to 650-3900 cm^-1,
AdamW lr 1e-3, batch 128 x 4 accumulation, checkpoint on greedy val top-1) with the formula input removed (`~data.Formula`), since their paper has no spectrum-only model.
Augmentation is their `combined` set (horizontal shift, smoothing, SMILES) plus their released
pseudo-experimental spectra, restricted to our training molecules so that no validation, test or NIST
molecule enters pretraining. Pretrain on our IBM-MD split (export_mma.py), test on the full IBM-MD test,
fine-tune on our NIST split, test on NIST; every test is decoded at beam 10 and scored with both metrics
(score.py). Formula-constrained decoding is off: it reads the formula from the target.

Runs inside the cluster image; their code runs from the venv in --venv.

    python -m matformer.baselines.alberts.run_mma --tag pre15 [--pt-epochs 60] [--ft-epochs 30]
        [--seed 1] [--nist-tag nist] [--test-max 10000] [--aug theirs|ours]

--seed sets PL_GLOBAL_SEED (their CLI calls seed_everything() without an argument); seed 1 keeps the
original job names. --nist-tag fine-tunes on another NIST export (e.g. nist_scaffold). --test-max sets
MMA_TEST_MAX, read by our patched copy of their predict_dataloader (they sample 10,000 test spectra at
random); 0 = the whole test set. --aug ours trains their model under our data protocol instead: no
augmentation and no pseudo-experimental spectra in IBM-MD pretraining, SMILES x6 in the NIST fine-tune
(jobs and results suffixed _ouraug).
"""
import argparse
import glob
import json
import os
import pickle
import subprocess
import sys

import numpy as np

ROOT = "/app/data/outputs/mma"
COMMON = ["splitting=given_splits", "data=ir/patches", "~data.Formula",
          "data.IR.preprocessor_arguments.patch_size=75", "data.IR.preprocessor_arguments.interpolation=True",
          "model=custom_model", "molecules=True", "model.lr=1e-3", "model.positional_encoding_type=learned",
          "model.gated_linear=True", "model.optimiser=adamw", "num_cpu=8"]


def sh(cmd, env, log):
    print("+", " ".join(cmd), flush=True)
    with open(log, "a") as out:
        r = subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
    if r.returncode:
        print(open(log).read()[-5000:])
        raise SystemExit(f"failed ({r.returncode}): {' '.join(cmd)}")


def run_dir(runs, job):
    """Lightning version folder of a finished job (their trainer copies the best checkpoint to best.ckpt)."""
    done = sorted(glob.glob(f"{runs}/{job}/version_*/checkpoints/best.ckpt"))
    return os.path.dirname(os.path.dirname(done[-1])) if done else None


def pseudo_subset(src, train_parquet, out):
    """Their pseudo-experimental spectra for our training molecules only (InChIKey skeleton match)."""
    if os.path.exists(f"{out}/dataset_info.json"):
        return out
    import pandas as pd
    from datasets import Dataset, load_from_disk
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    def skel(s):
        m = Chem.MolFromSmiles(s)
        return Chem.MolToInchiKey(m).split("-")[0] if m else None

    keep = {skel(s) for s in pd.read_parquet(train_parquet, columns=["smiles"]).smiles}
    ds = load_from_disk(src).select_columns(["smiles", "ir_spectra"])
    sk = [skel(s) for s in ds["smiles"]]
    idx = [i for i, k in enumerate(sk) if k in keep]
    print(f"pseudo-experimental: {len(idx)}/{len(ds)} spectra of training molecules", flush=True)
    # released spectra are already on their 650-3900 cm^-1 grid (1625 points), which their preprocessor
    # would interpolate again: put them back on the 1791-point 400-3982 grid of the rest of the data
    old_x, new_x = np.arange(650, 3900, 2), np.linspace(400, 3982, 1791)
    sub = ds.select(idx).map(lambda r: {"ir_spectra": np.interp(new_x, old_x, r["ir_spectra"], left=0, right=0)
                                        .astype(np.float32)})
    ref = Dataset.from_parquet(train_parquet).select_columns(["smiles", "ir_spectra"])
    sub.cast(ref.features).save_to_disk(out)
    return out


def score(pkl, out, tag, env):
    """Their pickled beams -> score.py (both metrics), n-best 10."""
    pred = pickle.load(open(pkl, "rb"))
    tgt_f, pred_f = f"{out}/tgt-{tag}.txt", f"{out}/pred-{tag}-b10.txt"
    with open(tgt_f, "w") as t, open(pred_f, "w") as p:
        for target, beams in zip(pred["targets"], pred["predictions"]):
            t.write(target.replace(" ", "") + "\n")
            beams = (list(beams) + [""] * 10)[:10]
            p.writelines(b.replace(" ", "") + "\n" for b in beams)
    js = f"{out}/metrics-{tag}_beam10.json"
    subprocess.run([sys.executable, "-m", "matformer.baselines.alberts.score", "--tgt", tgt_f, "--pred", pred_f,
                    "--n-best", "10", "--out", js, "--parquet", f"{out}/predictions-{tag}-b10.parquet"],
                   env=env, check=True)
    return json.load(open(js))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="pre15", help="pretraining export under ROOT/data/<tag>")
    p.add_argument("--venv", default="/app/data/envs/mma")
    p.add_argument("--pseudo", default=f"{ROOT}/zenodo/pseudo_experimental")
    p.add_argument("--pt-epochs", type=int, default=60)
    p.add_argument("--ft-epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--nist-tag", default="nist", help="NIST export under ROOT/data/<nist-tag>")
    p.add_argument("--test-max", type=int, default=10000, help="test spectra sampled by their trainer; 0 = all")
    p.add_argument("--aug", choices=["theirs", "ours"], default="theirs")
    args = p.parse_args()
    runs, data = f"{ROOT}/runs", f"{ROOT}/data"
    sfx = ("" if args.aug == "theirs" else "_ouraug") + ("" if args.seed == 1 else f"_s{args.seed}")
    if args.aug == "theirs":  # combined (shift, smoothing, SMILES x2) + pseudo-experimental; fine-tune without the latter
        pt_aug = ["augment=ir/combined"]
        ft_aug = ["augment=ir/combined", "augment.augment_data_path=null"]
    else:                     # our protocol: none in pretraining, SMILES x6 in the NIST fine-tune
        pt_aug = ["augment=no_augment"]
        ft_aug = ["augment=ir/smiles", "augment.augmentations.0.augment_fns.smiles_aug.n_augments=6",
                  "augment.augment_data_path=null"]
    out = f"{ROOT}/results/{args.tag}_spec{sfx}"
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, TOKENIZERS_PARALLELISM="False", HF_DATASETS_CACHE=f"{ROOT}/hf_cache",
               # their CLI seeds with DEFAULT_SETTINGS.default_seed (pydantic env DEFAULT_SEED, default 3247),
               # not PL_GLOBAL_SEED: seed 1 keeps their default so the existing seed-1 runs stay valid
               PYTHONWARNINGS="ignore", PL_GLOBAL_SEED=str(args.seed),
               DEFAULT_SEED=str(3247 if args.seed == 1 else args.seed),
               MMA_TEST_MAX=str(args.test_max or 10**9))
    py = f"{args.venv}/bin/python"
    train = [py, "-m", "analytical_fm.cli.training", f"working_dir={runs}"]
    results = json.load(open(f"{out}/results.json")) if os.path.exists(f"{out}/results.json") else {}

    # pretraining on our IBM-MD split
    pt_job = f"{args.tag}_spec{sfx}"
    if run_dir(runs, pt_job) is None:
        if args.aug == "theirs":
            aug = pseudo_subset(args.pseudo, f"{data}/{args.tag}/train.parquet", f"{data}/{args.tag}_pseudo")
            pt_aug = [*pt_aug, f"augment.augment_data_path={aug}"]
        os.makedirs(f"{runs}/{pt_job}", exist_ok=True)
        # interrupted mid-training (node preempted): their pretraining fit resumes from model_checkpoint_path
        partial = sorted(glob.glob(f"{runs}/{pt_job}/version_*/checkpoints/last.ckpt"), key=os.path.getmtime)
        resume = [f"model.model_checkpoint_path={partial[-1]}"] if partial else []
        sh(train + [f"job_name={pt_job}", f"data_path={data}/{args.tag}", *COMMON, f"trainer.epochs={args.pt_epochs}",
                    *pt_aug, *resume], env, f"{out}/pretrain.log")
    pt = run_dir(runs, pt_job)
    if pt is None:  # their CLI logs exceptions and exits 0
        raise SystemExit(f"pretraining left no best checkpoint; see {runs}/{pt_job}/loguru-training.log")
    pt_logits = f"{runs}/{pt_job}/test_data_logits_beam_10_0.pkl"
    if not os.path.exists(pt_logits) and os.path.exists(f"{pt}/checkpoints/last.ckpt"):
        # trained, but killed during the test (e.g. node preempted): resuming the final checkpoint skips the
        # finished epochs (Lightning restores the best-checkpoint record too) and goes straight to the test
        sh(train + [f"job_name={pt_job}", f"data_path={data}/{args.tag}", *COMMON, f"trainer.epochs={args.pt_epochs}",
                    *pt_aug, f"model.model_checkpoint_path={pt}/checkpoints/last.ckpt"], env, f"{out}/pretrain_test.log")
    if "ibm" not in results:
        results["ibm"] = score(f"{runs}/{pt_job}/test_data_logits_beam_10_0.pkl", out, "ibm", env)
        json.dump(results, open(f"{out}/results.json", "w"), indent=1)

    # NIST fine-tune from the best pretraining checkpoint, same augmentation minus pseudo-experimental
    # spectra (their 3,000-spectrum fine-tuning set is not released)
    ft_job = f"{pt_job}_ft_{args.nist_tag}"
    if run_dir(runs, ft_job) is None:
        os.makedirs(f"{runs}/{ft_job}", exist_ok=True)
        sh(train + [f"job_name={ft_job}", "finetuning=True", f"data_path={data}/{args.nist_tag}", *COMMON,
                    f"model.model_checkpoint_path={pt}/checkpoints/best.ckpt",
                    f"preprocessor_path={runs}/{pt_job}/preprocessor.pkl", f"trainer.epochs={args.ft_epochs}",
                    *ft_aug], env, f"{out}/finetune_{args.nist_tag}.log")
    if run_dir(runs, ft_job) is None:
        raise SystemExit(f"fine-tuning left no best checkpoint; see {runs}/{ft_job}/loguru-training.log")
    results[args.nist_tag] = score(f"{runs}/{ft_job}/test_data_logits_beam_10_0.pkl", out, args.nist_tag, env)
    json.dump(results, open(f"{out}/results.json", "w"), indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
