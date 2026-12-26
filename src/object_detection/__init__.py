"""
Closed-set object detection behind one interface, with classes mapped onto the label sets of public datasets.

Label sets, checkpoint licensing, options and NumPy result types import without ``torch``; the names that need it
(settings, detectors, presets, the one-config entry, device-resident results and the runtime options of
``inference_engine``) and the visualization names, which need OpenCV through ``image_drawing``, are imported on first
access.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .labels import Category, CategoryRow, CheckpointLabelMap, DatasetLabelSet, LabelLayout, LabelSet
from .licensing import UNDECLARED_LICENSE, CheckpointCatalog, CheckpointLicensing, CheckpointOrigin, TrainingDataset
from .options import DetectorBackend, PostProcessing
from .result import Detection, DetectionBatch, DetectionResult, ImageSize

if TYPE_CHECKING:
    from inference_engine import (
        CoreMLOptions,
        CudaOptions,
        Device,
        OnnxAccelerator,
        OnnxExecutionProvider,
        OnnxRuntimeOptions,
        Precision,
        RuntimeKind,
        TensorRTOptions,
        TritonModelConfig,
        TritonProtocol,
    )

    from .detection_config import DetectionConfig
    from .detector import ObjectDetector
    from .images import ImageInput
    from .preset_catalog import PresetCatalog
    from .settings import DetectorSettings
    from .tensor_result import DetectionTensors, PackedDetectionTensors
    from .visualization import (
        ColorMode,
        ColorPalette,
        ContrastTextColor,
        DetectionStyle,
        DetectionStyleConfig,
        DetectionVisualizer,
        DrawOrder,
        LabelFormat,
        ReferenceLength,
        ScaledLength,
        VisualizerConfig,
    )

_LAZY_MODULES: dict[str, str] = {
    "CoreMLOptions": "inference_engine",
    "CudaOptions": "inference_engine",
    "Device": "inference_engine",
    "OnnxAccelerator": "inference_engine",
    "OnnxExecutionProvider": "inference_engine",
    "OnnxRuntimeOptions": "inference_engine",
    "Precision": "inference_engine",
    "RuntimeKind": "inference_engine",
    "TensorRTOptions": "inference_engine",
    "TritonModelConfig": "inference_engine",
    "TritonProtocol": "inference_engine",
    "DetectionConfig": f"{__name__}.detection_config",
    "ObjectDetector": f"{__name__}.detector",
    "ImageInput": f"{__name__}.images",
    "PresetCatalog": f"{__name__}.preset_catalog",
    "DetectorSettings": f"{__name__}.settings",
    "DetectionTensors": f"{__name__}.tensor_result",
    "PackedDetectionTensors": f"{__name__}.tensor_result",
    "ColorMode": f"{__name__}.visualization",
    "ColorPalette": f"{__name__}.visualization",
    "ContrastTextColor": f"{__name__}.visualization",
    "DetectionStyle": f"{__name__}.visualization",
    "DetectionStyleConfig": f"{__name__}.visualization",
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
    "UNDECLARED_LICENSE",
    "Category",
    "CategoryRow",
    "CheckpointCatalog",
    "CheckpointLabelMap",
    "CheckpointLicensing",
    "CheckpointOrigin",
    "ColorMode",
    "ColorPalette",
    "ContrastTextColor",
    "CoreMLOptions",
    "CudaOptions",
    "DatasetLabelSet",
    "Detection",
    "DetectionBatch",
    "DetectionConfig",
    "DetectionResult",
    "DetectionStyle",
    "DetectionStyleConfig",
    "DetectionTensors",
    "DetectionVisualizer",
    "DetectorBackend",
    "DetectorSettings",
    "Device",
    "DrawOrder",
    "ImageInput",
    "ImageSize",
    "LabelFormat",
    "LabelLayout",
    "LabelSet",
    "ObjectDetector",
    "OnnxAccelerator",
    "OnnxExecutionProvider",
    "OnnxRuntimeOptions",
    "PackedDetectionTensors",
    "PostProcessing",
    "Precision",
    "PresetCatalog",
    "ReferenceLength",
    "RuntimeKind",
    "ScaledLength",
    "TensorRTOptions",
    "TrainingDataset",
    "TritonModelConfig",
    "TritonProtocol",
    "VisualizerConfig",
]
