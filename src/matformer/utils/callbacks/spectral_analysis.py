import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import wandb
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import WandbLogger
from rdkit import Chem


class SpectralAnalysisLogger(Callback):
    """Visualises how the model distributes attention/weight over the IR spectrum.

    Produces up to five W&B plots per test run:

      spectral/pool_weight_map
          Mean effective pool weight per spectral patch, overlaid on the mean
          spectrum.  Shows which wavenumber regions the CoCa spectrum CLS focuses
          on.  Method-agnostic: mean gives a flat reference; attention/losn/choquet
          give informative curves.

      spectral/choquet_group_heatmap
          (choquet pool only) K×N heatmap — each row is one spectral-group
          query's attention pattern over the N patches.  Shows what spectral
          "concepts" the K learned groups specialise in.

      spectral/choquet_interaction_matrix
          (choquet pool only) K×K heatmap of learned pairwise interaction weights.
          Positive values = synergy between those two groups (together they carry
          more signal than either alone).

      spectral/layer_gate_heatmap
          (when FuzzyEncoderFusion is active) N_patches × N_layers heatmap of
          mean gate probabilities.  Shows which encoder layers dominate at which
          spectral positions.

      spectral/layer_gate_bars
          (when FuzzyEncoderFusion is active) Bar chart of gate weight summed
          over spectral positions — overall layer importance.

    Parameters
    ----------
    n_batches : int
        Number of test batches to accumulate before averaging.  Larger = smoother
        curves but more memory.  Default 20.
    """

    def __init__(self, n_batches: int = 20):
        super().__init__()
        self.n_batches = n_batches
        self._batch_count   = 0
        self._pool_w_accum  = None   # running sum [N]
        self._group_accum   = None   # running sum [K, N]
        self._gate_accum    = None   # running sum [L_src, L_layers]
        self._spectra_accum = None   # running sum [spectra_len]
        self._n_spectra     = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def on_test_start(self, trainer, pl_module):
        self._batch_count   = 0
        self._pool_w_accum  = None
        self._group_accum   = None
        self._gate_accum    = None
        self._spectra_accum = None
        self._n_spectra     = 0

        # Enable weight export on pool and fusion modules
        pool = getattr(pl_module, "coca_spectrum_pool", None)
        if pool is not None:
            pool.export_weights = True

        fusion = getattr(pl_module, "encoder_fusion", None)
        if fusion is not None:
            fusion.export_gate = True

    def on_test_end(self, trainer, pl_module):
        pool = getattr(pl_module, "coca_spectrum_pool", None)
        if pool is not None:
            pool.export_weights = False

        fusion = getattr(pl_module, "encoder_fusion", None)
        if fusion is not None:
            fusion.export_gate = False

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if self._batch_count >= self.n_batches:
            return
        self._batch_count += 1

        # --- Pool weights ---
        pool = getattr(pl_module, "coca_spectrum_pool", None)
        if pool is not None and pool.last_patch_weights is not None:
            w = pool.last_patch_weights.float()           # [N]
            self._pool_w_accum = w if self._pool_w_accum is None else self._pool_w_accum + w

            if pool.last_group_attn is not None:
                g = pool.last_group_attn.float()          # [K, N]
                self._group_accum = g if self._group_accum is None else self._group_accum + g

        # --- Fusion gate ---
        fusion = getattr(pl_module, "encoder_fusion", None)
        if fusion is not None and fusion.last_layer_weights is not None:
            gp = fusion.last_layer_weights.float()        # [L_src, L_layers]
            self._gate_accum = gp if self._gate_accum is None else self._gate_accum + gp

        # --- Raw spectra for overlay ---
        spectra = outputs.get("spectra")
        if spectra is not None:
            s = spectra.detach().cpu().float().mean(0)    # [spectra_len]
            self._spectra_accum = s if self._spectra_accum is None \
                else self._spectra_accum + s
            self._n_spectra += 1

    def on_test_epoch_end(self, trainer, pl_module):
        if not isinstance(trainer.logger, WandbLogger):
            return
        if self._batch_count == 0:
            return

        wavenumbers = getattr(trainer.datamodule, "wavenumbers", None)
        pool        = getattr(pl_module, "coca_spectrum_pool", None)
        fusion      = getattr(pl_module, "encoder_fusion", None)
        pool_method = getattr(pool, "method", "mean") if pool is not None else None

        # Average accumulators
        pool_w = (self._pool_w_accum / self._batch_count) if self._pool_w_accum is not None else None
        group  = (self._group_accum  / self._batch_count) if self._group_accum  is not None else None
        gate   = (self._gate_accum   / self._batch_count) if self._gate_accum   is not None else None
        mean_spec = (self._spectra_accum / self._n_spectra) if self._spectra_accum is not None else None

        # Build patch-level x-axis
        patch_x = self._patch_axis(pool_w, mean_spec, wavenumbers, pool_method, pl_module)

        if pool_w is not None:
            self._plot_pool_weight_map(trainer, pool_w, mean_spec, patch_x, pool_method)

        if group is not None:
            self._plot_choquet_group_heatmap(trainer, group, patch_x)

        if pool is not None and pool_method == "choquet":
            self._plot_choquet_interaction_matrix(trainer, pool)

        if gate is not None:
            self._plot_layer_gate(trainer, gate, patch_x, fusion)

    # ------------------------------------------------------------------
    # Plot helpers
    # ------------------------------------------------------------------

    def _patch_axis(self, pool_w, mean_spec, wavenumbers, pool_method, pl_module):
        """Return a 1D array of x-axis values at patch resolution."""
        if pool_w is not None:
            N = len(pool_w)
        elif mean_spec is not None:
            patch_size = getattr(pl_module, "patch_size", 1)
            N = len(mean_spec) // patch_size
        else:
            return None

        if wavenumbers is not None:
            wn = np.asarray(wavenumbers)
            patch_size = max(1, len(wn) // N)
            # Representative wavenumber for each patch (midpoint)
            return np.array([wn[min(i * patch_size + patch_size // 2, len(wn) - 1)] for i in range(N)])
        else:
            return np.arange(N)

    def _plot_pool_weight_map(self, trainer, pool_w, mean_spec, patch_x, method):
        """Pool weight overlaid on mean spectrum."""
        w_np = pool_w.numpy()
        N    = len(w_np)
        x    = patch_x if patch_x is not None else np.arange(N)

        fig, ax1 = plt.subplots(figsize=(10, 3.5))
        ax2 = ax1.twinx()

        # Mean spectrum (patch-averaged for alignment)
        if mean_spec is not None:
            spec_np  = mean_spec.numpy()
            patch_sz = max(1, len(spec_np) // N)
            spec_patch = np.array([spec_np[i * patch_sz:(i + 1) * patch_sz].mean()
                                   for i in range(N)])
            ax1.fill_between(x, spec_patch, alpha=0.25, color="steelblue", label="Mean spectrum")
            ax1.set_ylabel("Mean absorbance", color="steelblue", fontsize=9)
            ax1.tick_params(axis="y", labelcolor="steelblue")

        ax2.plot(x, w_np, color="crimson", lw=1.5, label=f"Pool weight ({method})")
        ax2.fill_between(x, w_np, alpha=0.15, color="crimson")
        ax2.set_ylabel("Pool weight", color="crimson", fontsize=9)
        ax2.tick_params(axis="y", labelcolor="crimson")

        xlabel = "Wavenumber (cm⁻¹)" if patch_x is not None and patch_x[0] > 50 else "Patch index"
        ax1.set_xlabel(xlabel, fontsize=9)
        ax1.set_title(f"CoCa Spectrum Pool Weight Map  ·  method={method}", fontsize=10)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")

        plt.tight_layout()
        trainer.logger.experiment.log({"spectral/pool_weight_map": wandb.Image(fig)})
        plt.close(fig)

    def _plot_choquet_group_heatmap(self, trainer, group, patch_x):
        """K × N attention heatmap — one row per spectral group."""
        K, N = group.shape
        g_np = group.numpy()

        x    = patch_x if patch_x is not None else np.arange(N)
        fig, ax = plt.subplots(figsize=(12, max(2.5, K * 0.45)))
        im = ax.imshow(g_np, aspect="auto", cmap="YlOrRd",
                       extent=[x[0], x[-1], K - 0.5, -0.5])
        plt.colorbar(im, ax=ax, label="Attention weight")
        ax.set_yticks(range(K))
        ax.set_yticklabels([f"Group {i}" for i in range(K)], fontsize=8)
        xlabel = "Wavenumber (cm⁻¹)" if patch_x is not None and patch_x[0] > 50 else "Patch index"
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title("Choquet Spectral Group Attention Patterns\n"
                     "Each row = which patches one group query focuses on", fontsize=10)
        plt.tight_layout()
        trainer.logger.experiment.log({"spectral/choquet_group_heatmap": wandb.Image(fig)})
        plt.close(fig)

    def _plot_choquet_interaction_matrix(self, trainer, pool):
        """K × K heatmap of learned pairwise Choquet interaction weights."""
        K = pool.K
        with torch.no_grad():
            v, w = pool.aggregator.get_mobius_capacities()   # [G, K], [G, K(K-1)/2]
        singletons = v.mean(0).cpu().numpy()               # averaged over feature groups
        pairs = w.mean(0).cpu().numpy()
        mat   = np.zeros((K, K))
        idx   = 0
        for i in range(K):
            for j in range(i + 1, K):
                mat[i, j] = pairs[idx]
                mat[j, i] = pairs[idx]
                idx += 1
        np.fill_diagonal(mat, singletons)

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5),
                                 gridspec_kw={"width_ratios": [1, 3]})

        # Singleton weights bar
        axes[0].barh(range(K), singletons, color="steelblue", alpha=0.8)
        axes[0].set_yticks(range(K))
        axes[0].set_yticklabels([f"G{i}" for i in range(K)], fontsize=8)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Singleton weight", fontsize=9)
        axes[0].set_title("Group importance", fontsize=9)

        # Interaction matrix
        vabs = max(abs(mat.min()), abs(mat.max()), 1e-6)
        im   = axes[1].imshow(mat, cmap="RdBu_r", vmin=-vabs, vmax=vabs, aspect="auto")
        plt.colorbar(im, ax=axes[1], label="Interaction weight")
        axes[1].set_xticks(range(K))
        axes[1].set_yticks(range(K))
        axes[1].set_xticklabels([f"G{i}" for i in range(K)], fontsize=8)
        axes[1].set_yticklabels([f"G{i}" for i in range(K)], fontsize=8)
        axes[1].set_title("Pairwise synergy  (red = positive, blue = suppression)", fontsize=9)

        plt.suptitle("Choquet Pool — Learned Spectral Region Weights", fontsize=10, y=1.02)
        plt.tight_layout()
        trainer.logger.experiment.log({"spectral/choquet_interaction_matrix": wandb.Image(fig)})
        plt.close(fig)

    def _plot_layer_gate(self, trainer, gate, patch_x, fusion):
        """Layer gate heatmap (patch × layer) and per-layer bar chart."""
        L_src, L_layers = gate.shape
        g_np = gate.numpy()
        x    = patch_x if patch_x is not None else np.arange(L_src)
        # Trim x to L_src if it was built from pool weights at different resolution
        if len(x) != L_src:
            x = np.linspace(x[0], x[-1], L_src)

        fig, axes = plt.subplots(1, 2, figsize=(13, 3.5),
                                 gridspec_kw={"width_ratios": [3, 1]})

        # Heatmap: rows = layers, columns = spectral positions
        im = axes[0].imshow(
            g_np.T, aspect="auto", cmap="viridis",
            extent=[x[0], x[-1], L_layers - 0.5, -0.5],
        )
        plt.colorbar(im, ax=axes[0], label="Gate weight")
        axes[0].set_yticks(range(L_layers))
        axes[0].set_yticklabels([f"Layer {i+1}" for i in range(L_layers)], fontsize=8)
        xlabel = "Wavenumber (cm⁻¹)" if x[0] > 50 else "Patch index"
        axes[0].set_xlabel(xlabel, fontsize=9)
        axes[0].set_title("Encoder Fusion Gate — Layer Weight by Spectral Position\n"
                           "Bright = layer dominates at that wavenumber", fontsize=9)

        # Bar chart: overall layer importance (summed over positions)
        layer_importance = g_np.sum(axis=0)          # [L_layers]
        layer_importance /= layer_importance.sum()
        axes[1].barh(range(L_layers), layer_importance[::-1],
                     color="mediumpurple", alpha=0.8)
        axes[1].set_yticks(range(L_layers))
        axes[1].set_yticklabels([f"Layer {L_layers - i}" for i in range(L_layers)], fontsize=8)
        axes[1].set_xlabel("Relative importance", fontsize=9)
        axes[1].set_title("Layer\ncontribution", fontsize=9)

        fusion_name = getattr(fusion, "fusion", "?") if fusion is not None else "?"
        plt.suptitle(f"Encoder Fusion Gate  ·  fusion={fusion_name}", fontsize=10, y=1.02)
        plt.tight_layout()
        trainer.logger.experiment.log({"spectral/layer_gate_heatmap": wandb.Image(fig)})
        plt.close(fig)
