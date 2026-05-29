"""Multimodal fusion package: cross-attention and late-fusion strategies."""

from fusion.cross_attention import CrossAttentionFusion
from fusion.factory import TORCH_AVAILABLE, FusionModule, build_fusion
from fusion.late_fusion import LateFusion

__all__ = [
    "CrossAttentionFusion",
    "LateFusion",
    "build_fusion",
    "FusionModule",
    "TORCH_AVAILABLE",
]
