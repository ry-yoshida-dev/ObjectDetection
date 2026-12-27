"""The pinned checkpoints of every DETR family."""

from model_downloader import ModelWeights

from .publisher import DetrWeightsPublisher
from .tables.conditional_detr import CONDITIONAL_DETR_WEIGHTS
from .tables.d_fine import D_FINE_WEIGHTS
from .tables.dab_detr import DAB_DETR_WEIGHTS
from .tables.deformable_detr import DEFORMABLE_DETR_WEIGHTS
from .tables.detr import ORIGINAL_DETR_WEIGHTS
from .tables.lw_detr import LW_DETR_WEIGHTS
from .tables.rf_detr import RF_DETR_WEIGHTS
from .tables.rt_detr import RT_DETR_WEIGHTS
from .tables.rt_detr_v2 import RT_DETR_V2_WEIGHTS
from .tables.yolos import YOLOS_WEIGHTS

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

__all__ = ["DETR_WEIGHTS", "DetrWeightsPublisher"]
