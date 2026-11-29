"""Alberts et al. (ref. 5) baseline on our splits: IBM-MD pretrain -> NIST fine-tune -> test.

Model and optimiser are their `templates/transformer_template.yaml` (OpenNMT-py 3.0.4, 4+4-layer
transformer, d 512, ff 2048, noam lr 2.0, 8k warmup, 4096-token batches x 8 accumulation, label
smoothing 0.1, seed 3435); decoding is theirs (`-min_length 5`). Every test is decoded at beam 10
(their setting, n_best 10) and beam 50 (ours, n_best 50) and scored with both metrics (score.py).

Not specified in their repo, so chosen here and stated as such: the NIST fine-tune (continues
the pretraining run -- optimiser state, step count and so the noam rate, ~1.8e-4 at 250k -- on
NIST train; a step is ~80 spectra (4096-token batches of ~400-token sources x 8), ~39 steps per
NIST epoch, so validation and checkpoints every 50 steps, early stopping on validation perplexity
after 5 non-improving validations, test on the best one; the pretrained model is also tested on
NIST zero-shot), and
the shared vocabulary (built over IBM-MD + NIST train so the fine-tune needs no new tokens).

Runs inside the cluster image; OpenNMT lives in --onmt (installed with `pip --target`).

    python -m matformer.baselines.alberts.run_pipeline --variant formula [--train-steps 250000]
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

DATA = "/app/data/smiles_ir"
SOURCES = {
    "ibm": (f"{DATA}/IR_sim_data_isolated.parquet", f"{DATA}/splits/ibm_md_excl_nist.parquet"),
    "nist": (f"{DATA}/IR_exp_data_filtered_v2.parquet", f"{DATA}/splits/nist_random.parquet"),
}
GPU = "world_size: 1\ngpu_ranks: [0]\n"
MODEL = """
seed: 3435
decoder_type: transformer
encoder_type: transformer
word_vec_size: 512
hidden_size: 512
layers: 4
transformer_ff: 2048
heads: 8
accum_count: 8
optim: adam
adam_beta1: 0.9
adam_beta2: 0.998
decay_method: noam
learning_rate: 2.0
max_grad_norm: 0.0
batch_size: 4096
batch_type: tokens
normalization: tokens
dropout: 0.1
label_smoothing: 0.1
param_init: 0.0
param_init_glorot: true
position_encoding: true
report_every: 100
"""


def sh(cmd, env, log=None):
    print("+", " ".join(cmd), flush=True)
    out = open(log, "w") if log else None
    r = subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT if out else None)
    if r.returncode:
        if log:
            print(open(log).read()[-5000:])
        raise SystemExit(f"failed ({r.returncode}): {' '.join(cmd)}")


def corpus(name, d):
    return f"    {name}:\n        path_src: {d}/src-train.txt\n        path_tgt: {d}/tgt-train.txt\n"


def valid(d):
    return f"    valid:\n        path_src: {d}/src-val.txt\n        path_tgt: {d}/tgt-val.txt\n"


def best_step(log):
    """Checkpoint step with the lowest validation perplexity in an onmt_train log.

    Each validation is followed by the checkpoint saved at that step (valid == save steps).
    """
    ppl, best = None, (float("inf"), None)
    for line in open(log):
        m = re.search(r"Validation perplexity: ([\d.]+)", line)
        if m:
            ppl = float(m.group(1))
        m = re.search(r"Saving checkpoint .*_step_(\d+)\.pt", line)
        if m and ppl is not None:
            best = min(best, (ppl, int(m.group(1))))
            ppl = None
    return best[1]


def reselect_top1(ft_dir, data, out, tag, env, gpu=True):
    """Kept fine-tune checkpoint with the best greedy validation Top-1 (unique-valid metric, score.py).

    Only the last `keep_checkpoint` checkpoints exist (the perplexity-selected one and those up to early
    stopping, 5 validations later), so this re-selects within that window.
    """
    best = (-1.0, None)
    for ckpt in sorted(glob.glob(f"{ft_dir}/model_step_*.pt"), key=lambda f: int(re.findall(r"\d+", f)[-1])):
        step = re.findall(r"\d+", ckpt)[-1]
        pred, js = f"{out}/val-{tag}-{step}.txt", f"{out}/val-{tag}-{step}.json"
        if not os.path.exists(js):
            sh(["onmt_translate", "-model", ckpt, "-src", f"{data}/src-val.txt", "-output", pred,
                "-beam_size", "1", "-n_best", "1", "-min_length", "5", "-batch_size", "64"]
               + (["-gpu", "0"] if gpu else []), env, f"{out}/val-{tag}-{step}.log")
            sh([sys.executable, "-m", "matformer.baselines.alberts.score", "--tgt", f"{data}/tgt-val.txt",
                "--pred", pred, "--n-best", "1", "--out", js], env)
        top1 = json.load(open(js))["ours_unique_valid"]["top1"]
        print(f"greedy val top-1 {top1:.2f} at step {step}", flush=True)
        best = max(best, (top1, ckpt))
    return best[1]


def decode_and_score(model, data, out, tag, env, results, gpu=True):
    for beam in (10, 50):
        pred = f"{out}/pred-{tag}-b{beam}.txt"
        if not os.path.exists(pred):  # written under a temporary name so a crash leaves no partial file
            sh(["onmt_translate", "-model", model, "-src", f"{data}/src-test.txt", "-output", f"{pred}.tmp",
                "-beam_size", str(beam), "-n_best", str(beam), "-min_length", "5",
                "-batch_size", str(160 // beam)]  # 16 at beam 10; beam 50 at 16 ran out of memory on 80 GB
               + (["-gpu", "0"] if gpu else []), env, f"{out}/translate-{tag}-b{beam}.log")
            os.replace(f"{pred}.tmp", pred)
        for used in sorted({10, beam}):
            key = f"{tag}_beam{beam}" + ("" if used == beam else f"_first{used}")
            js = f"{out}/metrics-{key}.json"
            if os.path.exists(js):  # scored on an earlier run
                results[key] = json.load(open(js))
                continue
            sh([sys.executable, "-m", "matformer.baselines.alberts.score", "--tgt", f"{data}/tgt-test.txt",
                "--pred", pred, "--n-best", str(beam), "--beams-used", str(used), "--out", js]
               + (["--parquet", f"{out}/predictions-{tag}-b{beam}.parquet"] if used == beam else []), env)
            results[key] = json.load(open(js))
    json.dump(results, open(f"{out}/results.json", "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["formula", "noformula"], required=True)
    p.add_argument("--augmentation", default="N/A")
    p.add_argument("--ft-augmentation", default="N/A", help="NIST train augmentation for the fine-tune only")
    p.add_argument("--train-steps", type=int, default=250000)
    p.add_argument("--ft-max-steps", type=int, default=4000, help="fine-tune steps after pretraining (~100 NIST epochs)")
    p.add_argument("--ft-valid-steps", type=int, default=50)
    p.add_argument("--root", default="/app/data/outputs/alberts")
    p.add_argument("--onmt", default="/app/data/envs/onmt304")
    p.add_argument("--subset", type=int, default=0, help="smoke test: molecules per split")
    p.add_argument("--cpu", action="store_true", help="smoke test without a GPU")
    p.add_argument("--reselect-top1", action="store_true",
                   help="also test the kept fine-tune checkpoint with the best greedy val Top-1 (tag *_top1sel)")
    args = p.parse_args()
    out = f"{args.root}/{args.variant}" + (f"_smoke{args.subset}" if args.subset else "")
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=f"{args.onmt}:{os.environ.get('PYTHONPATH', '')}",
               PATH=f"{args.onmt}/bin:{os.environ['PATH']}", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
               PYTHONWARNINGS="ignore")

    for name, (data, manifest) in SOURCES.items():
        d = f"{out}/{name}"
        if not os.path.exists(f"{d}/tgt-test.txt"):
            sh([sys.executable, "-m", "matformer.baselines.alberts.export_onmt", "--data", data,
                "--manifest", manifest, "--out", d, "--augmentation", args.augmentation]
               + (["--no-formula"] if args.variant == "noformula" else [])
               + (["--limit", str(args.subset)] if args.subset else []), env)
    ibm, nist = f"{out}/ibm", f"{out}/nist"
    vocab = f"save_data: {out}/vocab\nsrc_vocab: {out}/vocab.src\ntgt_vocab: {out}/vocab.tgt\noverwrite: true\n"

    # shared vocabulary over both training sets
    cfg = f"{out}/vocab.yaml"
    open(cfg, "w").write(vocab + "data:\n" + corpus("ibm", ibm) + corpus("nist", nist))
    if not os.path.exists(f"{out}/vocab.tgt"):
        sh(["onmt_build_vocab", "-config", cfg, "-n_sample", "-1"], env, f"{out}/vocab.log")

    # pretraining on IBM-MD (their schedule)
    steps = args.train_steps
    pre = f"{out}/pre/model_step_{steps}.pt"
    # resume from the latest checkpoint after a worker loss (the data iterator restarts)
    saved = sorted(glob.glob(f"{out}/pre/model_step_*.pt"), key=lambda f: int(re.findall(r"\d+", f)[-1]))
    resume = f"train_from: {saved[-1]}\n" if saved and not os.path.exists(pre) else ""
    cfg = f"{out}/pretrain.yaml"
    open(cfg, "w").write(vocab + "data:\n" + corpus("ibm", ibm) + valid(ibm) + ("" if args.cpu else GPU) + MODEL
                         + f"save_model: {out}/pre/model\ntrain_steps: {steps}\nvalid_steps: {min(10000, steps)}\n"
                           f"save_checkpoint_steps: {min(10000, steps)}\nkeep_checkpoint: 10\nwarmup_steps: 8000\n"
                         + resume)
    if not os.path.exists(pre):
        sh(["onmt_train", "-config", cfg], env, f"{out}/pretrain.log")
    results = json.load(open(f"{out}/results.json")) if os.path.exists(f"{out}/results.json") else {}
    decode_and_score(pre, ibm, out, "ibm", env, results, not args.cpu)
    decode_and_score(pre, nist, out, "nist_zeroshot", env, results, not args.cpu)

    # NIST fine-tune continuing the pretraining run, best step by validation perplexity;
    # an augmented fine-tune gets its own train export and outputs, suffixed by the augmentation
    sfx = "" if args.ft_augmentation == "N/A" else f"_aug{args.ft_augmentation}"
    nist_ft = nist
    if sfx:
        nist_ft = f"{out}/nist{sfx}"
        if not os.path.exists(f"{nist_ft}/tgt-test.txt"):
            data, manifest = SOURCES["nist"]
            sh([sys.executable, "-m", "matformer.baselines.alberts.export_onmt", "--data", data,
                "--manifest", manifest, "--out", nist_ft, "--augmentation", args.ft_augmentation]
               + (["--no-formula"] if args.variant == "noformula" else [])
               + (["--limit", str(args.subset)] if args.subset else []), env)
    cfg = f"{out}/finetune{sfx}.yaml"
    open(cfg, "w").write(vocab + "data:\n" + corpus("nist", nist_ft) + valid(nist) + ("" if args.cpu else GPU) + MODEL
                         + f"save_model: {out}/ft{sfx}/model\ntrain_from: {pre}\nreset_optim: none\n"
                           f"train_steps: {steps + args.ft_max_steps}\nvalid_steps: {args.ft_valid_steps}\n"
                           f"save_checkpoint_steps: {args.ft_valid_steps}\nkeep_checkpoint: 20\n"
                           f"early_stopping: 5\nwarmup_steps: 8000\n")
    log = f"{out}/finetune{sfx}.log"
    if not os.path.exists(log) or best_step(log) is None:
        sh(["onmt_train", "-config", cfg], env, log)
    ft = f"{out}/ft{sfx}/model_step_{best_step(log)}.pt"
    results[f"nist{sfx}_best_checkpoint"] = ft
    decode_and_score(ft, nist, out, f"nist{sfx}", env, results, not args.cpu)
    if args.reselect_top1:
        sel = reselect_top1(f"{out}/ft{sfx}", nist, out, f"nist{sfx}", env, not args.cpu)
        results[f"nist{sfx}_top1sel_checkpoint"] = sel
        decode_and_score(sel, nist, out, f"nist{sfx}_top1sel", env, results, not args.cpu)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
