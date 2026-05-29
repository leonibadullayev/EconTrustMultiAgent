"""Late (concatenation) multimodal fusion.

Concatenates the per-modality embeddings and projects them back down to
``embed_dim`` with a single linear layer. As with the cross-attention variant,
the public :class:`LateFusion` name binds to a torch ``nn.Module`` when PyTorch
is installed and to an equivalent NumPy implementation otherwise.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from fusion.cross_attention import _pad_or_truncate  # shared helper

try:  # pragma: no cover
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    _TORCH_AVAILABLE = False


#: Modalities are padded/stacked to this many slots before concatenation so the
#: projection layer has a fixed input size regardless of how many modalities are
#: actually present for a given job.
MAX_MODALITIES = 3


if _TORCH_AVAILABLE:

    class LateFusion(nn.Module):
        """Concatenate modality embeddings, then project to ``embed_dim``."""

        def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.1) -> None:
            super().__init__()
            self.embed_dim = embed_dim
            self.project = nn.Sequential(
                nn.Linear(embed_dim * MAX_MODALITIES, embed_dim),
                nn.GELU(),
                nn.LayerNorm(embed_dim),
            )
            self.eval()

        def forward(self, concatenated: "torch.Tensor") -> "torch.Tensor":
            return self.project(concatenated)

        def fuse(self, vectors: List[Sequence[float]]) -> np.ndarray:
            slots = [np.zeros(self.embed_dim, dtype=np.float32) for _ in range(MAX_MODALITIES)]
            for i, vec in enumerate(vectors[:MAX_MODALITIES]):
                slots[i] = _pad_or_truncate(vec, self.embed_dim)
            concat = np.concatenate(slots).astype(np.float32)
            with torch.no_grad():
                fused = self.forward(torch.from_numpy(concat))
            return fused.detach().cpu().numpy().astype(np.float32)

else:

    class LateFusion:  # type: ignore[no-redef]
        """NumPy fallback: concatenate, project with a fixed seeded matrix."""

        def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.1) -> None:
            self.embed_dim = embed_dim
            rng = np.random.default_rng(1)
            self.weight = rng.normal(
                0, 1.0 / np.sqrt(embed_dim * MAX_MODALITIES),
                size=(embed_dim * MAX_MODALITIES, embed_dim),
            ).astype(np.float32)

        def fuse(self, vectors: List[Sequence[float]]) -> np.ndarray:
            slots = [np.zeros(self.embed_dim, dtype=np.float32) for _ in range(MAX_MODALITIES)]
            for i, vec in enumerate(vectors[:MAX_MODALITIES]):
                slots[i] = _pad_or_truncate(vec, self.embed_dim)
            concat = np.concatenate(slots)
            fused = concat @ self.weight
            # GELU-ish nonlinearity + normalisation.
            fused = 0.5 * fused * (1.0 + np.tanh(0.797885 * (fused + 0.044715 * fused ** 3)))
            mean, std = fused.mean(), fused.std() + 1e-6
            return ((fused - mean) / std).astype(np.float32)
