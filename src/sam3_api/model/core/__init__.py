"""Checkpoint-compatible mathematical primitives used by reconstructed SAM 3 modules.

The modules in this package are deliberately small, dependency-light adaptations of
the pinned upstream implementation.  They do not import the upstream ``sam3``
package at runtime.
"""

from .box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
from .common import LayerNorm2d, MLPBlock
from .data import FindStage, NestedTensor, interpolate
from .model_misc import (
    MLP,
    DotProductScoring,
    MultiheadAttentionWrapper,
    TransformerWrapper,
)
from .position_encoding import PositionEmbeddingSine

__all__ = [
    "DotProductScoring",
    "FindStage",
    "LayerNorm2d",
    "MLP",
    "MLPBlock",
    "MultiheadAttentionWrapper",
    "NestedTensor",
    "PositionEmbeddingSine",
    "TransformerWrapper",
    "box_cxcywh_to_xyxy",
    "box_xyxy_to_cxcywh",
    "interpolate",
]
