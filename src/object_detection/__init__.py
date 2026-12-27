"""
Closed-set object detection behind one interface, with classes mapped onto the class sets of public datasets.

Class sets, the weights catalog, the backend names and NumPy result types import without ``torch``; the names that need
it (settings, detectors, their loader, presets, configuration files and device-resident results) and the visualization
names, which need OpenCV through ``image_drawing``, are imported on first access. The enums of the classes, such as
``Coco80Class``, are in ``object_detection_format``, and how a detector runs is in ``inference_engine``.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .backends import DetectorBackend
from .backends.weights import DETECTION_WEIGHTS
from .classes import ClassSet, CustomClass, CustomClasses, DatasetClassSet
from .results import Detection, DetectionBatch, DetectionResult
from .settings.post_processing import PostProcessing

if TYPE_CHECKING:
    from .backends.detector import ObjectDetector
    from .backends.loader import DetectorLoader
    from .export import DetectorExporter
    from .results.tensors import DetectionTensors, PackedDetectionTensors
    from .settings.config_file import DetectionConfig
    from .settings.detector import DetectorSettings
    from .settings.presets import DETECTOR_PRESETS
    from .visualization import (
        ColorMode,
        DetectionStyle,
        DetectionVisualizer,
        DrawOrder,
        LabelFormat,
        ReferenceLength,
        ScaledLength,
        VisualizerConfig,
    )

_LAZY_MODULES: dict[str, str] = {
    "DetectionConfig": f"{__name__}.settings.config_file",
    "DetectorExporter": f"{__name__}.export",
    "DetectorLoader": f"{__name__}.backends.loader",
    "ObjectDetector": f"{__name__}.backends.detector",
    "DETECTOR_PRESETS": f"{__name__}.settings.presets",
    "DetectorSettings": f"{__name__}.settings.detector",
    "DetectionTensors": f"{__name__}.results.tensors",
    "PackedDetectionTensors": f"{__name__}.results.tensors",
    "ColorMode": f"{__name__}.visualization",
    "DetectionStyle": f"{__name__}.visualization",
    "DetectionVisualizer": f"{__name__}.visualization",
    "DrawOrder": f"{__name__}.visualization",
    "LabelFormat": f"{__name__}.visualization",
    "ReferenceLength": f"{__name__}.visualization",
    "ScaledLength": f"{__name__}.visualization",
    "VisualizerConfig": f"{__name__}.visualization",
}


def __getattr__(name: str) -> object:
    if name not in _LAZY_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_LAZY_MODULES[name]), name)


__all__ = [
    "DETECTION_WEIGHTS",
    "DETECTOR_PRESETS",
    "ClassSet",
    "ColorMode",
    "CustomClass",
    "CustomClasses",
    "DatasetClassSet",
    "Detection",
    "DetectionBatch",
    "DetectionConfig",
    "DetectionResult",
    "DetectionStyle",
    "DetectionTensors",
    "DetectionVisualizer",
    "DetectorBackend",
    "DetectorExporter",
    "DetectorLoader",
    "DetectorSettings",
    "DrawOrder",
    "LabelFormat",
    "ObjectDetector",
    "PackedDetectionTensors",
    "PostProcessing",
    "ReferenceLength",
    "ScaledLength",
    "VisualizerConfig",
]
