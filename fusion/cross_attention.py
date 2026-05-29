"""Cross-attention multimodal fusion.

When PyTorch is available, :class:`CrossAttentionFusion` is a real
``nn.Module`` built around ``nn.MultiheadAttention``: a learnable query token
attends over the per-modality embeddings and the attended output is the fused
representation. When PyTorch is *not* installed, the same public class name maps
to a NumPy implementation of scaled dot-product attention so the rest of the
system keeps working on a minimal CPU install.

Both variants expose the identical interface::

    fusion.fuse(list_of_1d_numpy_vectors) -> 1d numpy vector
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

try:  # pragma: no cover - exercised by whichever stack is installed
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    _TORCH_AVAILABLE = False


def _pad_or_truncate(vector: Sequence[float], dim: int) -> np.ndarray:
    """Return *vector* coerced to length *dim* (zero-padded or truncated)."""
    arr = np.asarray(list(vector), dtype=np.float32).ravel()
    if arr.shape[0] == dim:
        return arr
    if arr.shape[0] > dim:
        return arr[:dim]
    out = np.zeros(dim, dtype=np.float32)
    out[: arr.shape[0]] = arr
    return out


if _TORCH_AVAILABLE:

    class CrossAttentionFusion(nn.Module):
        """Learnable-query cross-attention over modality embeddings."""

        def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.1) -> None:
            super().__init__()
            # MultiheadAttention requires embed_dim divisible by num_heads.
            while embed_dim % num_heads != 0 and num_heads > 1:
                num_heads -= 1
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            self.attention = nn.MultiheadAttention(
                embed_dim, num_heads, dropout=dropout, batch_first=True
            )
            self.norm = nn.LayerNorm(embed_dim)
            self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
            self.eval()  # inference-only by default

        def forward(self, tokens: "torch.Tensor") -> "torch.Tensor":
            """``tokens`` of shape ``(seq, embed_dim)`` -> fused ``(embed_dim,)``."""
            x = tokens.unsqueeze(0)  # (1, seq, dim)
            query = self.query.expand(1, 1, self.embed_dim)
            attended, _ = self.attention(query, x, x)  # (1, 1, dim)
            fused = self.norm(attended.squeeze(0).squeeze(0))
            return fused

        def fuse(self, vectors: List[Sequence[float]]) -> np.ndarray:
            """Fuse a list of 1-D modality vectors into one ``embed_dim`` vector."""
            if not vectors:
                return np.zeros(self.embed_dim, dtype=np.float32)
            stacked = np.stack([_pad_or_truncate(v, self.embed_dim) for v in vectors])
            with torch.no_grad():
                fused = self.forward(torch.from_numpy(stacked.astype(np.float32)))
            return fused.detach().cpu().numpy().astype(np.float32)

else:

    class CrossAttentionFusion:  # type: ignore[no-redef]
        """NumPy fallback: single-query scaled dot-product attention."""

        def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.1) -> None:
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            rng = np.random.default_rng(0)
            # Fixed (seeded) projections stand in for the learned ones.
            self.w_q = rng.normal(0, 0.1, size=(embed_dim, embed_dim)).astype(np.float32)
            self.w_k = rng.normal(0, 0.1, size=(embed_dim, embed_dim)).astype(np.float32)

        def fuse(self, vectors: List[Sequence[float]]) -> np.ndarray:
            if not vectors:
                return np.zeros(self.embed_dim, dtype=np.float32)
            tokens = np.stack([_pad_or_truncate(v, self.embed_dim) for v in vectors])
            query = tokens.mean(axis=0, keepdims=True) @ self.w_q  # (1, dim)
            keys = tokens @ self.w_k                                # (seq, dim)
            scores = (query @ keys.T) / np.sqrt(self.embed_dim)     # (1, seq)
            scores = scores - scores.max()
            weights = np.exp(scores)
            weights = weights / (weights.sum() + 1e-9)
            fused = (weights @ tokens).ravel()                      # (dim,)
            # LayerNorm-style normalisation for parity with the torch path.
            mean, std = fused.mean(), fused.std() + 1e-6
            return ((fused - mean) / std).astype(np.float32)
