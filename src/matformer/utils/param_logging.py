import torch
import wandb
from fvcore.nn import FlopCountAnalysis, parameter_count_table

from matformer.models.transformer_base import BaseSmilesTransformer
    
def log_model_profile(model, cfg):
    """Log model parameter count, architecture stats, and FLOPs to the active W&B run summary."""
    if not wandb.run:
        return

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    profile = {
        "model/class": type(model).__name__,
        "model/total_params_M": round(total_params / 1e6, 3),
        "model/trainable_params_M": round(trainable_params / 1e6, 3),
    }

    # Architecture stats from Lightning hparams (d_model, depths, heads, etc.)
    hp = getattr(model, 'hparams', {})
    for key in ('d_model', 'num_heads', 'encoder_depth', 'decoder_depth'):
        if key in hp:
            profile[f"model/{key}"] = hp[key]
    # ViT-specific: patch geometry
    if hasattr(model, 'patch_size'):
        profile["model/patch_size"] = model.patch_size
        profile["model/num_patches"] = cfg.data.spectra_length // model.patch_size

    # FLOPs — BaseSmilesTransformer.forward(src_spectrum, target) signature
    # (covers SmilesViT; skip CycleGAN)
    if isinstance(model, BaseSmilesTransformer):
        try:
            if cfg.data.spectrum_mode == "discretized":
                dummy_spectrum = torch.zeros(1, int(cfg.data.slice_end - cfg.data.slice_start))
            else: # conrtinuous / SmilesViT
                dummy_spectrum = torch.zeros(1, cfg.data.truncated_length)
            dummy_target = torch.zeros(1, cfg.data.max_smiles_len, dtype=torch.long)
            flops = FlopCountAnalysis(model, (dummy_spectrum, dummy_target))
            flops.unsupported_ops_warnings(False)
            flops.uncalled_modules_warnings(False)
            profile["model/gflops"] = round(flops.total() / 1e9, 3)
        except Exception as e:
            print(f"[profile] FLOPs analysis skipped: {e}")

    wandb.run.summary.update(profile)

    param_table_str = parameter_count_table(model)
    with open("param_table.txt", "w") as f:
        f.write(param_table_str)
    wandb.save("param_table.txt")

    gflops_str = f"  GFLOPs={profile['model/gflops']}" if 'model/gflops' in profile else ""
    print(f"[profile] {type(model).__name__}  params={total_params / 1e6:.3f}M  trainable={trainable_params / 1e6:.3f}M{gflops_str}")