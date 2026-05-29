"""Factory that builds the configured multimodal fusion module.

Selection is driven by ``fusion.type`` in ``config.yaml`` (``cross_attention``
or ``late_fusion``). Both returned objects expose a uniform
``fuse(list_of_vectors) -> numpy vector`` method, so callers never need to know
whether a torch ``nn.Module`` or the NumPy fallback was instantiated.
"""

from __future__ import annotations

from typing import Any, Dict, Union

from fusion.cross_attention import CrossAttentionFusion, _TORCH_AVAILABLE
from fusion.late_fusion import LateFusion

FusionModule = Union[CrossAttentionFusion, LateFusion]

TORCH_AVAILABLE: bool = _TORCH_AVAILABLE


def build_fusion(config: Dict[str, Any]) -> FusionModule:
    """Instantiate the fusion module described by *config*.

    Parameters
    ----------
    config:
        The ``fusion`` section of the configuration (or any dict with the keys
        ``type``, ``embed_dim``, ``num_heads``, ``dropout``).

    Returns
    -------
    FusionModule
        A :class:`CrossAttentionFusion` or :class:`LateFusion` instance.
    """
    fusion_type = str(config.get("type", "cross_attention")).lower()
    embed_dim = int(config.get("embed_dim", 128))
    num_heads = int(config.get("num_heads", 4))
    dropout = float(config.get("dropout", 0.1))

    if fusion_type in {"late_fusion", "late", "concat", "concatenation"}:
        return LateFusion(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
    return CrossAttentionFusion(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
