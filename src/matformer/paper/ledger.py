"""Experiment ledger: every job behind the paper's tables, with its run id, checkpoint and predictions.

paper/ledger.csv is built once from the records of the runs we made (paper/provenance/): the revision run queue
(revision_queue_state.json; every IBM-MD pretraining, IBM-MD test and NIST fine-tune), the beam-10 NIST re-decodes
(beam10_redecode_jobs.json, beam10_redecode_dirs.txt), the ESI screens (screen_runs.json) and the baseline pipelines' output layout. Job ids follow registry.jobs(); `queue_job`
is the id the run had in our queue. Paths are relative to the outputs root (/app/data/outputs on our cluster,
the `outputs/` folder of the archive), except rows with location=local (decoded on a workstation).

    python -m matformer.paper ledger            # rebuild paper/ledger.csv
"""
from __future__ import annotations

import csv
import json
import os

from .registry import ARMS, BASELINES

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PROV = os.path.join(REPO, "paper", "provenance")
LEDGER = os.path.join(REPO, "paper", "ledger.csv")
PROJECT = "ethanmick-research/smiles-revision-main"
FIELDS = ["job", "arm", "stage", "variant", "seed", "queue_job", "wandb_project", "run_id", "checkpoint",
          "predictions", "location", "logged_top1", "logged_top5", "logged_top10", "note"]

# beam-10 NIST decodes of the headline arm: made on a workstation from its checkpoints, archived under this path
LOCAL_B10 = {"full_cw01": "predictions_b10_workstation/{rid}/test_predictions.parquet"}
# baseline prediction files under the outputs root, by (baseline, seed): (IBM-MD, NIST)
MMA = "mma/results/full_spec{sfx}/predictions-{split}-b10.parquet"
BASE_FILES = {
    "alberts2025": {s: (MMA.format(sfx=x, split="ibm"), MMA.format(sfx=x, split="nist"))
                    for s, x in ((1, ""), (2, "_s2"), (3, "_s3"))},
    "alberts2025_ouraug": {s: (MMA.format(sfx="_ouraug" + x, split="ibm"), MMA.format(sfx="_ouraug" + x, split="nist"))
                           for s, x in ((1, ""), (2, "_s2"), (3, "_s3"))},
    "alberts2025_scaffold": {1: ("", MMA.format(sfx="", split="nist_scaffold"))},
    "alberts2024": {1: ("alberts/noformula/predictions-ibm-b10.parquet",
                        "alberts/noformula/predictions-nist_top1sel-b10.parquet")},
    "alberts2024_formula": {1: ("alberts/formula/predictions-ibm-b10.parquet",
                                "alberts/formula/predictions-nist_top1sel-b10.parquet")},
}


# W&B run names of the screen arms (kube/ray/submit_screen.py stages A, D, PB, NC)
SCREEN_RUN = {
    **{f"screen_dec_{op}": f"screenA_{op}_s{{s}}" for op in ("dense", "sum", "losn", "losn_gs", "elos", "chimp", "chimp_id",
                                                               "softmax")},
    **{f"screen_depth_e{d}_{f}": f"screenD_e{d}_{q}_s{{s}}" for d in (6, 8)
       for f, q in (("none", "none"), ("losn", "losn"), ("choquet", "choquet_id"))},
    "screen_nist_rope": "screenNC_nc_dense_s{s}", "screen_nist_learned": "screenPB_pb_learned_s{s}",
    "screen_nist_sin": "screenPB_pb_sin_s{s}", "screen_nist_patch25": "screenPB_pb_patch25_s{s}",
    "screen_nist_patch150": "screenPB_pb_patch150_s{s}", "screen_nist_fusion": "screenNC_nc_full_s{s}",
    "screen_nist_nofusion": "screenNC_nc_none_s{s}", "screen_nist_dense_fusion": "screenNC_nc_dense_fusion_s{s}",
}


def _arm_of(queue_arm: str, kind: str) -> str:
    return "scratch_full" if kind == "scratch" else queue_arm


def build() -> list[dict]:
    state = json.load(open(os.path.join(PROV, "revision_queue_state.json")))
    redecode = {j["jid"]: j["rid"] for j in json.load(open(os.path.join(PROV, "beam10_redecode_jobs.json")))}
    # the re-decodes ran with W&B disabled, so each wrote under a random id: <tag> <dir> per line
    redecode_dir = dict(line.split() for line in open(os.path.join(PROV, "beam10_redecode_dirs.txt")) if line.strip())
    rows = []
    for qjid, s in sorted(state.items()):
        if qjid.startswith(("_", "base:")) or s.get("status") != "done":
            continue
        kind, qarm, seed = qjid.split(":")
        arm = _arm_of(qarm, kind)
        if arm not in ARMS:
            continue
        rid, tops = s.get("run_id"), s.get("tops") or {}
        variant = kind.split("_", 1)[1] if kind.startswith("nist_") else ""
        stage, job = {"pre": ("pretrain", f"pre:{arm}:{seed}"), "ibm": ("ibm_test", f"ibm:{arm}:{seed}"),
                      "scratch": ("scratch", f"scratch:{arm}:{seed}")}.get(
            kind, ("finetune", f"ft{'_' + variant if variant else ''}:{arm}:{seed}"))
        note = "IBM-MD test of the pretraining checkpoint, logged to the pretraining run" if kind == "ibm" else ""
        if kind == "pre":
            note = "test metrics: 8 IBM-MD test batches (full test: ibm job)"
        rows.append(dict(job=job, arm=arm, stage=stage, variant=variant, seed=seed[1:], queue_job=qjid,
                         wandb_project=PROJECT, run_id=rid,
                         checkpoint=f"checkpoints/{rid}/best-model.ckpt" if kind != "ibm" else "",
                         predictions=f"predictions/{rid}/test_predictions.parquet" if kind != "pre" else "",
                         location="pvc", logged_top1=tops.get("Top_1"), logged_top5=tops.get("Top_5"),
                         logged_top10=tops.get("Top_10"),
                         note=note or ("NIST test at beam 50" if stage in ("finetune", "scratch") else "")))
        # the beam-10 NIST test of this fine-tune (the paper's NIST numbers)
        if stage in ("finetune", "scratch"):
            b10 = f"b10{'_' + variant if variant else ''}{'_scratch' if kind == 'scratch' else ''}:{arm}:{seed}"
            if qjid in redecode:
                tag = qjid.replace(":", "_")
                rows.append(dict(job=b10, arm=arm, stage="nist_test", variant=variant, seed=seed[1:], queue_job=qjid,
                                 wandb_project="", run_id=rid, checkpoint="",
                                 predictions=f"redecode_b10/{tag}/{redecode_dir[tag]}/test_predictions.parquet", location="pvc",
                                 note="beam-10 re-decode of the fine-tuned checkpoint (W&B disabled)"))
            elif qarm in LOCAL_B10 and not variant:
                rows.append(dict(job=b10, arm=arm, stage="nist_test", variant="", seed=seed[1:], queue_job=qjid,
                                 wandb_project="", run_id=rid, checkpoint="",
                                 predictions=LOCAL_B10[qarm].format(rid=rid), location="archive",
                                 note="beam-10 decode of the fine-tuned checkpoint on a workstation"))
    # ESI screens (W&B project smiles-revision-screen; run names screen<stage>_<arm>_s<seed>, latest finished run)
    screens = json.load(open(os.path.join(PROV, "screen_runs.json")))
    for name, arm in ARMS.items():
        if not arm.screen:
            continue
        for s in arm.seeds:
            run = screens[SCREEN_RUN[name].format(s=s)]
            kind = "pre" if arm.pretrain else "scratch"
            rows.append(dict(job=f"{kind}:{name}:s{s}", arm=name, stage="pretrain" if arm.pretrain else "scratch",
                             variant="", seed=str(s), queue_job=SCREEN_RUN[name].format(s=s),
                             wandb_project="ethanmick-research/smiles-revision-screen", run_id=run["run_id"],
                             checkpoint=f"checkpoints/{run['run_id']}/best-model.ckpt",
                             predictions=f"predictions/{run['run_id']}/test_predictions.parquet", location="pvc",
                             logged_top1=run["logged_top1"],
                             note="screen; test: 2,048 IBM-MD molecules" if arm.pretrain else "screen; NIST test at beam 50"))
    for bjid, b in BASELINES.items():
        name, seed = bjid.split(":")
        ibm, nist = BASE_FILES[name][int(seed[1:])]
        for job, pred, what in ((f"baseline:{bjid}", nist, "NIST"), (f"baseline_ibm:{bjid}", ibm, "IBM-MD")):
            if pred:
                rows.append(dict(job=job, arm=name, stage="baseline", variant="", seed=seed[1:], queue_job="",
                                 wandb_project="", run_id="", checkpoint="", predictions=pred, location="pvc",
                                 note=f"{b['title']}, {what} test at beam 10; command: {b['cmd']}"
                                      + (f"; {b['note']}" if b.get("note") and what == "IBM-MD" else "")))
    return rows


def write(rows: list[dict], path: str = LEDGER) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def read(path: str = LEDGER) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))
