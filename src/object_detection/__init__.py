"""
Closed-set object detection behind one interface, with classes mapped onto the class sets of public datasets.

Class sets, the weights catalog, the backend names and NumPy result types import without ``torch``; the names that need
it (settings, detectors, presets, the one-config entry, device-resident results and the runtime options of
``inference_engine``) and the visualization names, which need OpenCV through ``image_drawing``, are imported on first
access. The enums of the classes, such as ``Coco80Class``, are in ``object_detection_format``.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from image_size import ImageSize

from .backends import DetectorBackend
from .classes import ClassSet, CustomClass, CustomClasses, DatasetClassSet
from .post_processing import PostProcessing
from .result import Detection, DetectionBatch, DetectionResult
from .weights import DETECTION_WEIGHTS

if TYPE_CHECKING:
    from image_container import ImageInput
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

    from .config import DetectionConfig
    from .detector import ObjectDetector
    from .export import DetectorExporter
    from .presets import DETECTOR_PRESETS
    from .result.tensors import DetectionTensors, PackedDetectionTensors
    from .settings import DetectorSettings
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
    "DetectionConfig": f"{__name__}.config",
    "DetectorExporter": f"{__name__}.export",
    "ObjectDetector": f"{__name__}.detector",
    "DETECTOR_PRESETS": f"{__name__}.presets",
    "ImageInput": "image_container",
    "DetectorSettings": f"{__name__}.settings",
    "DetectionTensors": f"{__name__}.result.tensors",
    "PackedDetectionTensors": f"{__name__}.result.tensors",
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
    "ColorMode",
    "CoreMLOptions",
    "CudaOptions",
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
    "DetectorSettings",
    "Device",
    "DrawOrder",
    "ImageInput",
    "ImageSize",
    "LabelFormat",
    "ClassSet",
    "ObjectDetector",
    "OnnxAccelerator",
    "OnnxExecutionProvider",
    "OnnxRuntimeOptions",
    "PackedDetectionTensors",
    "PostProcessing",
    "Precision",
    "ReferenceLength",
    "RuntimeKind",
    "ScaledLength",
    "TensorRTOptions",
    "TritonModelConfig",
    "TritonProtocol",
    "VisualizerConfig",
]
