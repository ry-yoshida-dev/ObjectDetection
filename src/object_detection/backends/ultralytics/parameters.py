from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath
from typing import TYPE_CHECKING, override

from model_downloader import ModelDownloader

from ..parameters import DetectorParameters

if TYPE_CHECKING:
    from ...settings import DetectorSettings
    from .detector import UltralyticsDetector


@dataclass(frozen=True, kw_only=True)
class UltralyticsParameters(DetectorParameters):
    """
    Parameters of the Ultralytics models: the ``parameters`` section of ``DetectorSettings`` with
    ``backend: ultralytics``.

    ``weights`` of the settings is the name of catalog weights or the path of a file the library made: an ``.onnx``
    export, run with ``runtime: onnx``, or a ``.pt`` checkpoint, run with ``runtime: pytorch``.

    Attributes
    ----------
    input_width : int
        Width images are letterboxed to, in pixels.
    input_height : int
        Height images are letterboxed to, in pixels.
    nms_iou_threshold : float
        IoU above which the less confident of two boxes of a class is removed, in ``[0, 1]``. Models that predict each
        object once, such as YOLO26, ignore it.

    Raises
    ------
    ValueError
        If a side of the input is not a positive multiple of 32, the largest stride of the models, or
        ``nms_iou_threshold`` is outside ``[0, 1]``.
    """

    input_width: int = 640
    input_height: int = 640
    nms_iou_threshold: float = 0.5

    def __post_init__(self) -> None:
        if min(self.input_width, self.input_height) <= 0 or self.input_width % 32 or self.input_height % 32:
            raise ValueError(
                f"input sides must be positive multiples of 32. got {self.input_width}x{self.input_height}"
            )
        if not 0.0 <= self.nms_iou_threshold <= 1.0:
            raise ValueError(f"nms_iou_threshold must be in [0, 1]. got {self.nms_iou_threshold}")

    @override
    def check(self, settings: DetectorSettings) -> None:
        """
        Reject settings the library does not run or would not follow.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters.

        Raises
        ------
        ValueError
            If ``runtime`` does not suit the weights, ``onnx_runtime`` is changed, which the library sets up itself,
            or ``precision`` is ``bfloat16``.
        """
        # Imported here because importing object_detection loads these parameters but not inference_engine.
        from inference_engine import OnnxRuntimeOptions, Precision, RuntimeKind

        match settings.runtime:
            case RuntimeKind.TRITON:
                raise ValueError(f"backend {settings.backend} runs in this process; set runtime to onnx or pytorch.")
            case RuntimeKind.ONNX:
                suffix: str = ".onnx"
            case RuntimeKind.PYTORCH:
                suffix = ".pt"
        if settings.is_catalog_weights and settings.runtime is not RuntimeKind.ONNX:
            raise ValueError(f"{settings.weights} is an ONNX file; set runtime to onnx.")
        if not settings.is_catalog_weights and PurePath(settings.weights).suffix != suffix:
            raise ValueError(f"runtime {settings.runtime} needs a {suffix} file. got {settings.weights}")
        if settings.runtime is RuntimeKind.ONNX and settings.onnx_runtime != OnnxRuntimeOptions():
            raise ValueError(
                f"backend {settings.backend} opens ONNX Runtime by itself, for device; leave onnx_runtime unset."
            )
        if settings.precision is Precision.BFLOAT16:
            raise ValueError(f"backend {settings.backend} runs in float32 or float16. got {settings.precision}")

    @override
    def build_detector(self, settings: DetectorSettings, model_downloader: ModelDownloader) -> UltralyticsDetector:
        """
        Load the model ``settings.weights`` names with the Ultralytics library.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        UltralyticsDetector
            Loaded detector.

        Raises
        ------
        ModuleNotFoundError
            If the extra ``ultralytics`` is not installed.
        """
        from .detector import UltralyticsDetector

        return UltralyticsDetector.load(settings, self, model_downloader)
