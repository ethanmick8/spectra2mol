# structured config schema (currently only top-level)

from dataclasses import dataclass, field
from typing import Any, Optional
import os

from omegaconf import MISSING, OmegaConf

# ${asset:<path>}: files shipped inside the package (tokenizers), independent of the data root
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
if not OmegaConf.has_resolver("asset"):
    OmegaConf.register_new_resolver("asset", lambda rel: os.path.join(ASSETS, rel))

@dataclass
class PathConfig:
    # data root: data/smiles_ir/{IR_exp_data_filtered_v2,IR_sim_data_isolated}.parquet, splits/, tokenizers
    project_root: str = "${oc.env:MATFORMER_ROOT,/app}"
    results: str = "${paths.project_root}/results"
    splits: str = "${paths.project_root}/data/smiles_ir/splits"
    outputs: str = "${paths.project_root}/data/outputs"
    checkpoints: str = "${paths.outputs}/checkpoints"
    predictions: str = "${paths.outputs}/predictions"
    data_cache: str = "${paths.outputs}/data_cache"
    legacy_checkpoints: Optional[str] = None
    ir_exp_data_high_res: str = "${paths.project_root}/data/smiles_ir/IR_exp_data_filtered_v2.parquet"
    ir_sim_data: str = "${paths.project_root}/data/smiles_ir/IR_sim_data_isolated.parquet"
    ape_vocab: str = "${paths.project_root}/data/smiles_ir/vocab_ape_pubchem100k.json"
    ma_tokenizer: str = "${asset:tokenizers/smiles}"
    formula_tokenizer_sim: str = "${asset:tokenizers/formula_sim}"
    formula_tokenizer_exp: str = "${asset:tokenizers/formula_exp}"


@dataclass
class MainConfig:
    # the high-level groups
    model: Any = MISSING
    data: Any = MISSING
    trainer: Any = MISSING
    logger: Any = MISSING
    samples: Any = None

    # global experiment configuration
    project_name: str = MISSING
    run_name: str = MISSING
    mode: str = MISSING
    run_id: Optional[str] = None
    # checkpoint file to load in fine_tune / test / predict_samples (instead of looking run_id up)
    ckpt_path: Optional[str] = None
    # mode=train: fixed W&B id for this run; if <paths.checkpoints>/<resume_id>/last.ckpt exists the run
    # resumes from it (unattended retries after node preemption), else it starts fresh under that id
    resume_id: Optional[str] = None
    version: str = "1.0.0"
    matmul_precision: str = "medium"
    seed: int = 1337
    debug: bool = False
    freeze_encoder_initially: bool = False
    gpu_fraction: float = 1.0
    # "auto" (attach to a running Ray cluster), a Ray address, or "local" (private single-node instance)
    ray_address: str = "auto"
    # custom Ray resource the GPU task must land on (pins a run to one worker group, e.g. gpu_b)
    ray_resource: Optional[str] = None
    analysis_level: str = "full"

    # paths
    paths: PathConfig = field(default_factory=PathConfig)

# Pickle compatibility stub — checkpoints saved when TokenizerConfig existed in this
# module will fail to unpickle without it. The dataclass content doesn't matter;
# only the qualified name `matformer.schema.TokenizerConfig` needs to resolve.
@dataclass
class TokenizerConfig:
    pass


def validate_config(cfg: MainConfig):
    if not cfg.project_name.startswith("smiles-"):
        raise ValueError(f"Invalid 'project_name': {cfg.project_name}. Must start with 'smiles-'")
    if cfg.get("analysis_level", "full") not in ("full", "core"):
        raise ValueError(f"analysis_level must be 'full' or 'core', got {cfg.analysis_level!r}")
    if not 0 < float(cfg.get("gpu_fraction", 1.0)) <= 1:
        raise ValueError(f"gpu_fraction must be in (0, 1], got {cfg.gpu_fraction}")