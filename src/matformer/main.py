"""Training / fine-tuning / testing entry point (Hydra + PyTorch Lightning, dispatched through Ray).

    python -m matformer.main +experiment=full_cw01 +stage=pretrain seed=1          # see conf/experiment
    python -m matformer.main ... ray_address=local                                 # single machine, no cluster

Modes
  train        fit from scratch, then test the best checkpoint
  resume       continue an interrupted fit of run_id (same W&B run, same weights)
  fine_tune    load a pretrained checkpoint (run_id or ckpt_path), fit on the configured data, test
  test         test a checkpoint (run_id or ckpt_path) on the configured data
  predict_samples   run a checkpoint over loose spectrum CSVs without ground truth (conf/samples)

Checkpoints are written to <paths.checkpoints>/<run id>/best-model.ckpt. A checkpoint is found by run id
under paths.checkpoints, downloaded from the W&B project if missing there, or taken from `ckpt_path`.

Ray: `ray_address=auto` attaches to a running cluster (kube/ray/cluster.yaml); `ray_address=local` starts a
private single-node Ray instance, so the same code path runs on one workstation.
"""
import os
import sys
import time

import hydra
import ray
import torch
import wandb
from hydra.core.config_store import ConfigStore
from hydra.utils import get_class, instantiate
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint

import matformer.models
from matformer.utils.param_logging import log_model_profile
from matformer.utils.protocol import protocol_overrides
from matformer.utils.wandb import WandbSession

from .schema import MainConfig, validate_config

#### SETUP ####

cs = ConfigStore.instance()
cs.store(name="base_config", node=MainConfig)

# alias legacy naming conventions (checkpoints pickled before the package rename)
sys.modules["models"] = matformer.models

# register resolvers for yaml arithmetic
if not OmegaConf.has_resolver("eval"):
    OmegaConf.register_new_resolver("eval", eval)

# custom Ray resource carried by the GPU worker that hosts the dataset actors; a local Ray instance
# declares it itself (see main)
DATA_RESOURCE = "data_worker"


@ray.remote(resources={DATA_RESOURCE: 0.01})  # pinned to the GPU worker via custom resource; no GPU budget
class DataProvider:  # persistent storage (actor)
    def __init__(self, data_path: str, ir_column: str):
        import pyarrow.parquet as pq
        print(f"Loading {data_path} into Ray object store...")
        names = set(pq.ParquetFile(data_path).schema_arrow.names)
        cols = [c for c in ("smiles", "y", "flag") if c in names]
        # ignore pandas metadata: row order must match the split manifest exactly
        self.data = pq.read_table(data_path, columns=cols).to_pandas(ignore_metadata=True)
        # the wavenumber grid is identical for every row: read it once, not per row
        self.wavenumbers = None
        if "x" in names:
            first = pq.ParquetFile(data_path).read_row_group(0, columns=["x"]).column("x")
            if len(first) and first[0].is_valid:
                import numpy as np
                self.wavenumbers = np.asarray(first[0].as_py(), dtype=np.float32)

    def get_data(self):
        return self.data

    def get_wavenumbers(self):
        return self.wavenumbers


@ray.remote(num_cpus=0)
def _handle_usable(actor) -> bool:
    """Deserialising the handle in a fresh worker is what fails for a stale actor."""
    return True


_LEGACY_ACTOR_NAMES = {  # names of the actors already resident on the paper's cluster (avoid a second copy)
    "IR_exp_data_filtered_v2.parquet": "dataset_exp",
    "IR_sim_data_isolated.parquet": "dataset_sim",
}


def _actor_name(data_path: str) -> str:
    """One detached actor per dataset file, shared by every job that reads it."""
    import hashlib
    if os.path.basename(data_path) in _LEGACY_ACTOR_NAMES:
        return _LEGACY_ACTOR_NAMES[os.path.basename(data_path)]
    stem = os.path.splitext(os.path.basename(data_path))[0]
    return f"dataset_{stem}_{hashlib.sha1(data_path.encode()).hexdigest()[:6]}"


def _ensure_dataset_actor(cfg):
    """Return the (detached, reused across jobs) DataProvider actor for cfg.data.data_path.

    Passing the handle (not an ObjectRef) defers DataFrame materialisation to the worker that needs it,
    so disk-cache hits skip it.
    """
    path = cfg.data.data_path
    name = _actor_name(path)
    # get_if_exists: concurrent jobs share one actor instead of racing to create it. After a worker-pod
    # restart the registered actor can be stale (its handle no longer deserialises in a new worker); kill
    # it and create a fresh one.
    for _ in range(5):
        actor = DataProvider.options(name=name, lifetime="detached", get_if_exists=True).remote(
            path, cfg.data.get("ir_column", "y"))
        try:
            ray.get(_handle_usable.remote(actor), timeout=300)
            return actor
        except Exception as e:
            print(f"dataset actor {name} unusable ({e.__class__.__name__}); recreating")
            try:
                ray.kill(actor)
            except Exception:
                pass
            time.sleep(10)
    raise RuntimeError(f"could not obtain a usable dataset actor {name}")


def _local_checkpoint(cfg, run_id) -> str | None:
    """Best checkpoint of run_id under paths.checkpoints (or the pre-revision checkpoint dir)."""
    for root in (cfg.paths.checkpoints, cfg.paths.get("legacy_checkpoints")):
        if not root:
            continue
        for _name in ("best-model.ckpt", "model.ckpt"):
            _candidate = os.path.join(root, str(run_id), _name)
            if os.path.exists(_candidate):
                return _candidate
    return None


def _prepare_resume_dir(cfg) -> str | None:
    """mode=train with resume_id: the last.ckpt to resume from, or None for a fresh start.

    A fresh start must not reuse a directory holding an earlier attempt's best-model.ckpt: Lightning would
    then save the new best as best-model-v1.ckpt and _local_checkpoint would pick the stale file. Such a
    directory (an attempt killed before its first validation) is moved aside, not deleted."""
    run_dir = os.path.join(cfg.paths.checkpoints, str(cfg.resume_id))
    last = os.path.join(run_dir, "last.ckpt")
    if os.path.isfile(last):
        return last
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        aside = f"{run_dir}_stale_{int(time.time())}"
        os.rename(run_dir, aside)
        print(f"[resume] {run_dir} has no last.ckpt; moved the earlier attempt to {aside}")
    return None


def _drop_last_checkpoint(cfg, run_id):
    """last.ckpt only exists to resume an interrupted fit; once the run is tested it is redundant."""
    last = os.path.join(cfg.paths.checkpoints, str(run_id), "last.ckpt")
    if os.path.isfile(last):
        os.remove(last)


def _resolve_checkpoint(cfg) -> str:
    """Local path of the checkpoint to load: ckpt_path, else run_id's best checkpoint (fetched from W&B
    into paths.checkpoints if it is not there)."""
    if cfg.get("ckpt_path"):
        if not os.path.isfile(cfg.ckpt_path):
            raise FileNotFoundError(f"ckpt_path {cfg.ckpt_path} does not exist")
        return cfg.ckpt_path
    if not cfg.run_id:
        raise ValueError(f"mode={cfg.mode} needs run_id=<run id> or ckpt_path=<file>")
    found = _local_checkpoint(cfg, cfg.run_id)
    if found:
        return found
    pvc_dir = f"{cfg.paths.checkpoints}/{cfg.run_id}"
    print(f"Checkpoint not in {cfg.paths.checkpoints}, downloading from W&B into {pvc_dir}...")
    with WandbSession(project=cfg.project_name, root=pvc_dir) as session:
        return session.get_artifact('model', cfg.run_id, alias='best')


def _load_pretrained(cfg, ckpt_path):
    """The pretrained model with this run's architecture-independent settings (optimiser, scheduler, loss,
    evaluation protocol) taken from the current config rather than from the checkpoint."""
    ModelClass = get_class(cfg.model._target_)
    return ModelClass.load_from_checkpoint(
        ckpt_path,
        patch_embedding=cfg.model.patch_embedding,
        smiles_embedding=cfg.model.smiles_embedding,
        encoder_layer=cfg.model.encoder_layer,
        decoder_layer=cfg.model.decoder_layer,
        formula_encoder=cfg.model.formula_encoder,
        final_output_head=cfg.model.final_output_head,
        tokenizer=cfg.model.tokenizer,
        loss_strategy=cfg.model.loss_strategy,
        use_differential_lr=cfg.model.use_differential_lr,
        lr_scheduler=cfg.model.lr_scheduler,
        # this run's optimisation + evaluation protocol, not the pretraining run's
        optimizer=cfg.model.optimizer,
        lr_warmup=cfg.model.lr_warmup,
        **protocol_overrides(cfg),
        aux_heads=cfg.model.get('aux_heads', {}),
        strict=False,
    )


@ray.remote(num_gpus=1.0)
def evaluate_samples(cfg):
    """mode=predict_samples: run a checkpoint over the CSVs in cfg.samples (no ground truth, so none of the
    dataset machinery applies)."""
    from pytorch_lightning import seed_everything

    from matformer.inference.sample_eval import run_sample_eval

    seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision(cfg.matmul_precision)
    ckpt_path = _resolve_checkpoint(cfg)
    print(f"--- Evaluating standalone samples with checkpoint: {ckpt_path} ---")
    run_sample_eval(cfg, ckpt_path)


# No task retries: a retry after the worker node dies starts training from scratch and reuses the
# dead dataset actor's handle; failing lets the submitter requeue with a fresh, validated actor.
@ray.remote(num_gpus=1.0, max_retries=0)
def execute_workflow(cfg, data_actor):
    from pytorch_lightning import seed_everything
    seed_everything(cfg.seed, workers=True)

    current_run_id = None
    ckpt_path = None
    if cfg.mode in ('resume', 'fine_tune', 'test'):
        ckpt_path = _resolve_checkpoint(cfg)
        if cfg.mode in ('resume', 'test') and cfg.run_id:  # reuse the run, not start a new one
            current_run_id = cfg.run_id

    torch.set_float32_matmul_precision(cfg.matmul_precision)

    if cfg.mode == 'fine_tune':
        model = _load_pretrained(cfg, ckpt_path)
        if cfg.freeze_encoder_initially:  # optionally preserve the pretrained representations
            for param in model.transformer_encoder.parameters():
                param.requires_grad = False
            if hasattr(model, 'patch_embedding'):
                for param in model.patch_embedding.parameters():
                    param.requires_grad = False
    else:
        model = instantiate(cfg.model)
    datamodule = instantiate(cfg.data, data_ref=data_actor)

    # W&B logger (WANDB_MODE=offline needs no account); the run id names the checkpoint directory
    config_dict = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    resume_last = None
    if cfg.mode == 'train' and cfg.get("resume_id"):
        current_run_id, resume_last = cfg.resume_id, _prepare_resume_dir(cfg)
    logger = instantiate(cfg.trainer.logger,
                         id=current_run_id,
                         resume=("allow" if cfg.mode in ('train', 'test') else "must") if current_run_id else None)
    logger.log_hyperparams(config_dict)
    trainer = instantiate(cfg.trainer, logger=logger)

    # checkpoints (best-model on the checkpoint metric) in a per-run directory
    for cb in trainer.callbacks:
        if isinstance(cb, ModelCheckpoint):
            cb.dirpath = f"{cfg.paths.checkpoints}/{logger.experiment.id}"
    if cfg.mode == 'train' and cfg.get("resume_id"):  # last.ckpt after every validation, for resume_id restarts
        # on the LAST ModelCheckpoint (Lightning runs them last, in order): earlier ones have then recorded this
        # epoch, so the snapshot carries every callback's current state
        [cb for cb in trainer.callbacks if isinstance(cb, ModelCheckpoint)][-1].save_last = True

    if wandb.run:
        with open("hydra_config.yaml", "w") as f:
            f.write(OmegaConf.to_yaml(cfg, resolve=True))
        wandb.save("hydra_config.yaml")
    log_model_profile(model, cfg)

    if cfg.mode == 'train':
        print(f"--- {'Resuming interrupted training run ' + cfg.resume_id if resume_last else 'Starting new training run'} ---")
        trainer.fit(model, datamodule, ckpt_path=resume_last)
        trainer.test(model, datamodule, ckpt_path="best")
        if cfg.get("resume_id"):
            _drop_last_checkpoint(cfg, logger.experiment.id)
    elif cfg.mode == 'resume':
        print(f"--- Resuming training from: {ckpt_path} ---")
        trainer.fit(model, datamodule, ckpt_path=ckpt_path)
        trainer.test(model, datamodule, ckpt_path="best")
    elif cfg.mode == 'fine_tune':
        print(f"--- Fine-tuning from: {ckpt_path} ---")
        trainer.fit(model, datamodule)
        trainer.test(model, datamodule, ckpt_path="best")
    elif cfg.mode == 'test':
        print(f"--- Testing: {ckpt_path} ---")
        trainer.test(model, datamodule, ckpt_path=ckpt_path)
    else:
        raise ValueError(f"unknown mode {cfg.mode!r}")

    _write_run_record(cfg, logger.experiment.id, trainer, ckpt_path)
    if wandb.run is not None:
        print(f"Finalizing W&B run {wandb.run.id}...")
        wandb.finish()


def _write_run_record(cfg, run_id, trainer, loaded_ckpt):
    """<paths.outputs>/runs/<run_name>.json: what a finished job produced (read by matformer.paper)."""
    import json
    best = None
    for cb in trainer.callbacks:
        if isinstance(cb, ModelCheckpoint) and cb.best_model_path:
            best = cb.best_model_path
            break
    metrics = {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith("test")}
    record = dict(run_name=cfg.run_name, run_id=str(run_id), mode=cfg.mode, seed=cfg.seed,
                  checkpoint=best or loaded_ckpt, loaded_checkpoint=loaded_ckpt,
                  predictions=os.path.join(cfg.paths.predictions, str(run_id), "test_predictions.parquet"),
                  metrics=metrics, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out = os.path.join(cfg.paths.outputs, "runs")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{cfg.run_name}.json"), "w") as f:
        json.dump(record, f, indent=1)
    print(f"[run record] {os.path.join(out, cfg.run_name + '.json')}: run_id={run_id}")


# figure-only test-time analyses, dropped by analysis_level=core
_FIGURE_CALLBACKS = {
    "matformer.utils.callbacks.moe_analysis.MoETestAnalyzer",
    "matformer.utils.callbacks.spectral_analysis.SpectralAnalysisLogger",
}
_FIGURE_FLAGS = ("embedding_umap", "umap_table", "fragment_analysis", "mcs", "conformal",
                 "narrowing", "draw_structures")


def apply_analysis_level(cfg):
    """analysis_level=core: keep accuracy metrics and the prediction export, drop figure analyses
    (UMAPs, fragment/BRICS/scaffold, MoE/spectral plots); all metrics stay recomputable offline."""
    if cfg.get("analysis_level", "full") != "core":
        return
    callbacks = [cb for cb in cfg.trainer.callbacks if cb.get("_target_") not in _FIGURE_CALLBACKS]
    for cb in callbacks:
        if cb.get("_target_", "").endswith("TestSmilesLogger"):
            for flag in _FIGURE_FLAGS:
                if flag in cb:
                    cb[flag] = False
    cfg.trainer.callbacks = callbacks
    if "test_attributions" in cfg.model:
        cfg.model.test_attributions = False


#### MAIN DRIVER ###

def _pin(cfg):
    """Ray options that place the GPU task on the worker group holding cfg.ray_resource (if set)."""
    res = cfg.get("ray_resource")
    return {"resources": {res: 0.01}} if res else {}


def init_ray(cfg):
    """Attach to a cluster (ray_address=auto or an address) or start a private local instance."""
    if cfg.get("ray_address", "auto") == "local":
        ray.init(namespace="matformer", ignore_reinit_error=True, include_dashboard=False,
                 num_gpus=torch.cuda.device_count(), resources={DATA_RESOURCE: 1.0})
    else:
        ray.init(address=cfg.get("ray_address", "auto"), namespace="research", ignore_reinit_error=True)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg):
    validate_config(cfg)
    OmegaConf.resolve(cfg)
    apply_analysis_level(cfg)
    init_ray(cfg)
    gpu = cfg.gpu_fraction if torch.cuda.is_available() or cfg.get("ray_address", "auto") != "local" else 0

    if cfg.mode == 'predict_samples':  # loose CSV spectra: no dataset actor
        ray.get(evaluate_samples.options(num_gpus=gpu, **_pin(cfg)).remote(cfg))
        return
    data_actor = _ensure_dataset_actor(cfg)
    ray.get(execute_workflow.options(num_gpus=gpu, **_pin(cfg)).remote(cfg, data_actor))


if __name__ == "__main__":
    main()
