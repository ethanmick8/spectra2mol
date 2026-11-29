import torch.nn as nn


class LinearPatchEmbedding(nn.Module):
    """
    Standard non-overlapping patch embedding: reshape into patches, linear project to d_model.

    Input:  [B, spec_len]
    Output: [B, spec_len // patch_size, d_model]
    """
    def __init__(self, patch_size: int, d_model: int):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(patch_size, d_model)

    def forward(self, spec):
        B, L = spec.shape
        num_patches = L // self.patch_size
        patches = spec[:, :num_patches * self.patch_size].reshape(B, num_patches, self.patch_size)
        return self.proj(patches)  # [B, num_patches, d_model]


class SpectralPatchEmbedding(nn.Module):
    """
    Patch-based spectrum embedding from JPCA 2025 (Figure 1b).

    Each scalar intensity is first projected to d_model, then intra-patch
    self-attention is applied before aggregating to a single patch token.

    Pipeline:
      1. Point embedding:   [B, spec_len]       -> [B, N/P, P, D]
      2. Intra-patch MHA:   [B*(N/P), P, D]     -> [B*(N/P), P, D]
      3. Flatten + project: [B, N/P, P*D]       -> [B, N/P, D]

    Input:  [B, spec_len]
    Output: [B, spec_len // patch_size, d_model]
    """
    def __init__(self, patch_size: int, d_model: int, nhead: int):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.point_embed = nn.Linear(1, d_model)
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, batch_first=True
        )
        self.projection = nn.Linear(patch_size * d_model, d_model)

    def forward(self, spec):
        B, L = spec.shape
        num_patches = L // self.patch_size
        spec = spec[:, :num_patches * self.patch_size]

        # 1. Embed each scalar: [B, N*P, 1] -> [B, N*P, D] -> [B, N, P, D]
        embedded = self.point_embed(spec.unsqueeze(-1))
        embedded = embedded.reshape(B, num_patches, self.patch_size, self.d_model)

        # 2. Intra-patch attention — merge batch and patch dims
        patches = embedded.reshape(B * num_patches, self.patch_size, self.d_model)
        attended, _ = self.attention(patches, patches, patches)

        # 3. Flatten P*D per patch and project to D
        attended = attended.reshape(B, num_patches, self.patch_size * self.d_model)
        return self.projection(attended)  # [B, num_patches, d_model]


class SwinPatchEmbedding(nn.Module):
    """
    Sliding-window (SWIN-style) 1D patch embedding.

    Extracts overlapping windows using stride < patch_size, giving the encoder
    a denser, locally-overlapping view of the spectrum.

        num_windows = (spec_len - patch_size) // stride + 1

    Input:  [B, spec_len]
    Output: [B, num_windows, d_model]
    """
    def __init__(self, patch_size: int, stride: int, d_model: int):
        super().__init__()
        if stride >= patch_size:
            raise ValueError(
                f"stride ({stride}) must be < patch_size ({patch_size}) for overlapping windows. "
                "Use LinearPatchEmbedding for non-overlapping (stride == patch_size) patches."
            )
        self.patch_size = patch_size
        self.stride = stride
        self.proj = nn.Linear(patch_size, d_model)

    def forward(self, spec):
        # spec:    [B, spec_len]
        # windows: [B, num_windows, patch_size]  (via unfold)
        windows = spec.unfold(dimension=1, size=self.patch_size, step=self.stride)
        return self.proj(windows)  # [B, num_windows, d_model]
