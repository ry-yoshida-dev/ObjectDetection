"""The weights the presets of this package name."""

from model_downloader import ModelCatalog

from .tables.conditional_detr import CONDITIONAL_DETR_WEIGHTS
from .tables.d_fine import D_FINE_WEIGHTS
from .tables.dab_detr import DAB_DETR_WEIGHTS
from .tables.deformable_detr import DEFORMABLE_DETR_WEIGHTS
from .tables.detr import DETR_WEIGHTS
from .tables.lw_detr import LW_DETR_WEIGHTS
from .tables.rf_detr import RF_DETR_WEIGHTS
from .tables.rt_detr import RT_DETR_WEIGHTS
from .tables.rt_detr_v2 import RT_DETR_V2_WEIGHTS
from .tables.yolos import YOLOS_WEIGHTS

DETECTION_WEIGHTS: ModelCatalog = ModelCatalog(
    weights=(
        *D_FINE_WEIGHTS,
        *RF_DETR_WEIGHTS,
        *RT_DETR_WEIGHTS,
        *RT_DETR_V2_WEIGHTS,
        *LW_DETR_WEIGHTS,
        *DETR_WEIGHTS,
        *DEFORMABLE_DETR_WEIGHTS,
        *CONDITIONAL_DETR_WEIGHTS,
        *DAB_DETR_WEIGHTS,
        *YOLOS_WEIGHTS,
    )
)
"""
Every checkpoint the presets of this package name, with its pinned files, digests, licensing and origin.

The checkpoints are declared per family under ``weights/tables``, each module citing its sources. Each is named after
its Hugging Face repository, such as ``"detr-resnet-50"``, and also found by the repository id,
``"facebook/detr-resnet-50"``.
"""
