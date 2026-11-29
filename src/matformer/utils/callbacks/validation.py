from pytorch_lightning import LightningModule, Trainer
from rdkit.Chem import rdRascalMCES
import wandb
from pytorch_lightning.loggers import WandbLogger
import gc
import os
import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt
import seaborn as sns

from .base import BaseSmilesLogger
from matformer.utils.smiles_analysis import draw_2d_structure
from matformer.utils.conformal import canonical
from matformer.models.components.moe import MoEBlock

class ValSmilesLogger(BaseSmilesLogger):
    def __init__(self, num_val_samples=5, draw_structures=False):
        super().__init__()
        self.num_val_samples = num_val_samples
        self.draw_structures = draw_structures
        
    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        # logging for the first batch of validation only
        if batch_idx == 0:
            preds = outputs["preds"][:self.num_val_samples]
            targets = outputs["targets"][:self.num_val_samples]
            
            # decode
            target_str = pl_module.tokenizer.batch_decode(targets, skip_special_tokens=True)
            pred_str = pl_module.tokenizer.batch_decode(preds, skip_special_tokens=True)
            
            # Create a W&B Table for THIS specific epoch's look at Batch 0
            cols = ["epoch", "target", "prediction"]
            if self.draw_structures:
                cols += ["target_structure", "pred_structure"]
            table = wandb.Table(columns=cols)
            
            for t, p in zip(target_str, pred_str):
                row_data = [trainer.current_epoch, t.replace(' ', ''), p.replace(' ', '')]
                if self.draw_structures:
                    row_data.append(draw_2d_structure(t))
                    row_data.append(draw_2d_structure(p))
                table.add_data(*row_data)
            
            # Log to wandb
            trainer.logger.experiment.log({"val_evolution": table})
    
    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        gc.collect()
        torch.cuda.empty_cache()
        
class PeriodicTopKCallback(BaseSmilesLogger):
    """Runs full beam-search generation on a capped validation subset every N epochs
    and logs top-1 / top-10 exact canonical SMILES accuracy."""

    def __init__(self, every_n_epochs: int = 5, max_samples: int = 256):
        super().__init__()
        self.every_n_epochs = every_n_epochs
        self.max_samples = max_samples
        self._buffered_batches = []
        self._sample_count = 0

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if self._sample_count >= self.max_samples:
            return
        spectra, smiles_targets, formula_data, frag = batch[0], batch[1], batch[2], batch[3]
        fps = batch[4] if len(batch) > 4 else None
        remaining = self.max_samples - self._sample_count
        bs = spectra.size(0)
        if bs > remaining:
            spectra = spectra[:remaining]
            smiles_targets = smiles_targets[:remaining]
            if isinstance(formula_data, torch.Tensor):
                formula_data = formula_data[:remaining]
            if frag is not None and isinstance(frag, torch.Tensor):
                frag = frag[:remaining]
            if fps is not None and isinstance(fps, torch.Tensor):
                fps = fps[:remaining]
            bs = remaining
        buf = (
            spectra.detach().cpu(),
            smiles_targets.detach().cpu(),
            formula_data.detach().cpu() if isinstance(formula_data, torch.Tensor) else formula_data,
            frag.detach().cpu() if isinstance(frag, torch.Tensor) else frag,
        )
        if fps is not None:
            buf = buf + (fps.detach().cpu(),)
        self._buffered_batches.append(buf)
        self._sample_count += bs

    def on_validation_epoch_end(self, trainer, pl_module):
        if (trainer.current_epoch + 1) % self.every_n_epochs != 0 or not self._buffered_batches:
            self._buffered_batches.clear()
            self._sample_count = 0
            return

        device = pl_module.device
        all_true, all_preds = [], []
        pl_module.eval()
        for buf_batch in self._buffered_batches:
            batch = tuple(
                t.to(device) if isinstance(t, torch.Tensor) else t for t in buf_batch
            )
            preds, *_ = pl_module.predict_step(batch, 0)  # [B, K, S]
            _, smiles_targets, *_ = batch
            true_strs = pl_module.tokenizer.batch_decode(smiles_targets, skip_special_tokens=True)
            for b in range(preds.size(0)):
                all_true.append(true_strs[b].replace(' ', ''))
                beams = pl_module.tokenizer.batch_decode(preds[b], skip_special_tokens=True)
                all_preds.append([s.replace(' ', '') for s in beams])

        top1 = top10 = 0
        for true_s, preds_list in zip(all_true, all_preds):
            true_can = canonical(true_s) or true_s
            cans = [(canonical(p) or p) for p in preds_list]
            if cans and cans[0] == true_can:
                top1 += 1
            if any(c == true_can for c in cans[:10]):
                top10 += 1

        n = len(all_true)
        if n > 0:
            pl_module.log("val/periodic/top1", top1 / n, sync_dist=True)
            pl_module.log("val/periodic/top10", top10 / n, sync_dist=True)

        self._buffered_batches.clear()
        self._sample_count = 0


class MoERoutingLogger(BaseSmilesLogger):
    def __init__(self, num_experts, log_every_n_epochs=1):
        super().__init__()
        self.num_experts = num_experts
        self.log_every_n_epochs = log_every_n_epochs
        self.epoch_indices = []
        self.epoch_expert_outputs = []  # list of [N, top_k, D] cpu tensors from decoder MoE blocks

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Only collect for the first few batches to save memory
        if batch_idx < 10:
            for name, module in pl_module.named_modules():
                if isinstance(module, MoEBlock):
                    if module.last_indices is not None:
                        self.epoch_indices.append(module.last_indices.detach().cpu())
                    if 'decoder' in name and module.last_expert_outputs is not None:
                        self.epoch_expert_outputs.append(module.last_expert_outputs.cpu())

    def on_validation_epoch_end(self, trainer, pl_module):
        if (trainer.current_epoch + 1) % self.log_every_n_epochs != 0:
            return
        if not self.epoch_indices:
            return

        # 1. Aggregate all indices [Total_Tokens, K]
        all_indices = torch.cat(self.epoch_indices, dim=0)
        self.epoch_indices.clear() # Reset for next time

        # 2. Create Global Utilization Map
        # We'll visualize the distribution of experts over the validation sample
        # Shape: [Num_Experts, Sample_Size]
        num_tokens = min(all_indices.shape[0], 1000) # Cap for visualization
        usage_matrix = torch.zeros(self.num_experts, num_tokens)
        
        for k in range(all_indices.shape[1]): # Iterate through Top-K
            token_idx = torch.arange(num_tokens)
            expert_idx = all_indices[:num_tokens, k]
            usage_matrix[expert_idx, token_idx] = 1.0

        # 3. Plotting
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(usage_matrix, cmap="viridis", cbar=False, ax=ax)
        ax.set_title(f"MoE Routing Heatmap - Epoch {trainer.current_epoch}")
        ax.set_xlabel("Token Sample Index")
        ax.set_ylabel("Expert ID")

        trainer.logger.experiment.log({"Routing/Heatmap": wandb.Image(fig)})
        plt.close(fig)
        
        # Calculate how many tokens each expert handled
        counts = torch.histc(all_indices.float(), bins=self.num_experts, min=0, max=self.num_experts-1)
        probs = counts / counts.sum()

        # Entropy: Higher is better (more balanced)
        entropy = -torch.sum(probs * torch.log(probs + 1e-9))
        pl_module.log("val/moe_routing_entropy", entropy)

        # Gini Coefficient (0 = perfect equality, 1 = total inequality)
        # Low Gini = Good load balancing
        sorted_probs, _ = torch.sort(probs)
        n = self.num_experts
        index = torch.arange(1, n + 1)
        gini = (torch.sum((2 * index - n - 1) * sorted_probs)) / (n * torch.sum(sorted_probs))
        pl_module.log("val/moe_gini_coefficient", gini)

        # Mean pairwise cosine similarity between raw decoder expert outputs
        if self.epoch_expert_outputs:
            all_outputs = torch.cat(self.epoch_expert_outputs, dim=0).float()  # [N_total, top_k, D]
            top_k = all_outputs.size(1)
            normed = F.normalize(all_outputs, dim=-1)
            gram = torch.bmm(normed, normed.transpose(1, 2))  # [N_total, top_k, top_k]
            triu_mask = torch.triu(torch.ones(top_k, top_k, dtype=torch.bool), diagonal=1)
            mean_sim = gram[:, triu_mask].mean().item()
            pl_module.log("val/moe_expert_cosine_sim", mean_sim)
            self.epoch_expert_outputs.clear()
      
'''class TrainSmilesLogger(pl.Callback):
    def __init__(self):
        super().__init__()
           
    def on_train_end(self):
        if isinstance(self.logger, WandbLogger):
            # Create a new Artifact object
            artifact = wandb.Artifact(
                name=f"model-{self.logger.version}", 
                type="model",
                description="SmilesTransformer weights and tokenizer"
            )
            
            # Save weights and tokenizer to a temp folder
            with tempfile.TemporaryDirectory() as tmp_dir:
                torch.save(self.state_dict(), f"{tmp_dir}/weights.pt")
                self.tokenizer.save_pretrained(tmp_dir)
                
                # Add the whole folder to the artifact
                artifact.add_dir(tmp_dir)
                
                # Log it to the current run
                self.logger.experiment.log_artifact(artifact)'''