"""Q2 (V3.1 core snapshot): robust multimodal sentiment modelling.

This is a trimmed, self-contained copy of the modules required to rebuild and
run the V3.1 model.  The original project kept thin compatibility shims at
``q2/data.py`` / ``q2/masking.py`` that re-exported the real implementations
from ``q2.core.*``; those shims are dropped here and the imports below point
straight at ``q2.core``.
"""

from .core.data import (
    AlignedDataBundle,
    AlignedMultimodalDataset,
    Attachment3AlignedDataset,
    FeatureNormalizer,
    load_text_feature_cache,
)
from .core.masking import BlockMaskConfig, BlockMaskSampler, IIDMaskConfig, IIDMaskSampler, MaskScenario

__all__ = [
    "AlignedDataBundle",
    "AlignedMultimodalDataset",
    "Attachment3AlignedDataset",
    "FeatureNormalizer",
    "load_text_feature_cache",
    "BlockMaskConfig",
    "BlockMaskSampler",
    "IIDMaskConfig",
    "IIDMaskSampler",
    "MaskScenario",
]
