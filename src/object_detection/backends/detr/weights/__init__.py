"""The pinned checkpoints of every DETR family."""

from model_downloader import ModelWeights

from .conditional_detr import CONDITIONAL_DETR_WEIGHTS
from .d_fine import D_FINE_WEIGHTS
from .dab_detr import DAB_DETR_WEIGHTS
from .deformable_detr import DEFORMABLE_DETR_WEIGHTS
from .detr import ORIGINAL_DETR_WEIGHTS
from .lw_detr import LW_DETR_WEIGHTS
from .rf_detr import RF_DETR_WEIGHTS
from .rt_detr import RT_DETR_WEIGHTS
from .rt_detr_v2 import RT_DETR_V2_WEIGHTS
from .yolos import YOLOS_WEIGHTS

DETR_WEIGHTS: tuple[ModelWeights, ...] = (
    *D_FINE_WEIGHTS,
    *RF_DETR_WEIGHTS,
    *RT_DETR_WEIGHTS,
    *RT_DETR_V2_WEIGHTS,
    *LW_DETR_WEIGHTS,
    *ORIGINAL_DETR_WEIGHTS,
    *DEFORMABLE_DETR_WEIGHTS,
    *CONDITIONAL_DETR_WEIGHTS,
    *DAB_DETR_WEIGHTS,
    *YOLOS_WEIGHTS,
)
"""Every checkpoint the ``detr`` presets name; ``DETECTION_WEIGHTS`` takes them in."""

__all__ = ["DETR_WEIGHTS"]
