"""The weights every backend offers, in one catalog."""

from model_downloader import ModelCatalog

from .backends.detr.weights import DETR_WEIGHTS
from .backends.rtmdet.weights import RTMDET_WEIGHTS
from .backends.ultralytics.weights import ULTRALYTICS_WEIGHTS
from .backends.yolox.weights import YOLOX_WEIGHTS

DETECTION_WEIGHTS: ModelCatalog = ModelCatalog(
    weights=(*DETR_WEIGHTS, *YOLOX_WEIGHTS, *RTMDET_WEIGHTS, *ULTRALYTICS_WEIGHTS)
)
"""
All weights the presets of this package name, with their pinned files, digests, licensing and origin.

Each backend declares its own weights in its folder. They are named after where they are published, such as
``"detr-resnet-50"``, and those of a Hugging Face repository are also found by its id, ``"facebook/detr-resnet-50"``.
"""
