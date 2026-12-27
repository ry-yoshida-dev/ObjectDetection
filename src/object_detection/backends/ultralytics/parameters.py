from dataclasses import dataclass
from pathlib import PurePath

from dataclass_initializer import DataclassInitializer
from inference_engine import OnnxRuntimeOptions, Precision, RuntimeKind

from ...settings.detector import DetectorSettings
from ..weights import DETECTION_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class UltralyticsParameters:
    """
    Parameters of the Ultralytics models: the ``parameters`` section of ``DetectorSettings`` with
    ``backend: ultralytics``.

    ``weights.name`` of the settings is the name of catalog weights or the path of a file the library made: an ``.onnx``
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

    @classmethod
    def from_settings(cls, settings: DetectorSettings) -> "UltralyticsParameters":
        """
        Build the parameters of settings, which the library must be able to run and follow.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``backend: ultralytics``.

        Returns
        -------
        UltralyticsParameters
            The parameters.

        Raises
        ------
        TypeError
            If a parameter has a value of another type.
        ValueError
            If a parameter is unknown or invalid, ``runtime`` does not suit the weights, ``onnx_runtime`` is changed,
            which the library sets up itself, or ``precision`` is ``bfloat16``.
        """
        parameters: UltralyticsParameters = DataclassInitializer.build(cls, settings.parameters)
        match settings.execution.runtime:
            case RuntimeKind.TRITON:
                raise ValueError(f"backend {settings.backend} runs in this process; set runtime to onnx or pytorch.")
            case RuntimeKind.ONNX:
                suffix: str = ".onnx"
                if settings.execution.onnx_runtime != OnnxRuntimeOptions():
                    raise ValueError(
                        f"backend {settings.backend} opens ONNX Runtime by itself; leave onnx_runtime unset."
                    )
            case RuntimeKind.PYTORCH:
                suffix = ".pt"
                if settings.execution.precision is Precision.BFLOAT16:
                    raise ValueError(f"backend {settings.backend} runs in float32 or float16, not bfloat16.")
        if settings.weights.name in DETECTION_WEIGHTS:
            if settings.execution.runtime is not RuntimeKind.ONNX:
                raise ValueError(f"{settings.weights.name} is an ONNX file; set runtime to onnx.")
        elif PurePath(settings.weights.name).suffix != suffix:
            raise ValueError(f"runtime {settings.execution.runtime} needs a {suffix} file. got {settings.weights.name}")
        return parameters
