from dataclasses import dataclass
from pathlib import PurePath
from typing import Self, override

from inference_engine import RuntimeKind
from model_downloader import WeightFormat

from ...settings.detector import DetectorSettings
from ..model_parameters import ModelParameters
from ..weights import DETECTION_WEIGHTS
from .network.architecture import YoloxArchitecture
from .normalization import YoloxNormalization


@dataclass(frozen=True, kw_only=True)
class YoloxParameters(ModelParameters):
    """
    Parameters of YOLOX: the ``parameters`` section of ``DetectorSettings`` with ``backend: yolox``.

    ``weights.name`` of the settings is that of catalog weights or a file: with ``runtime: pytorch`` a checkpoint of the
    YOLOX training code, such as the ``.pth`` files of the authors or the ``.pth.tar`` files of ByteTrack; with ``onnx``
    an ``.onnx`` file, exported by ``tools/export_onnx.py`` of the YOLOX repository without ``--decode_in_inference``,
    as every published one is. The network predicts boxes at every grid cell, so overlapping ones are removed here. The
    defaults are those of ``demo/ONNXRuntime/onnx_inference.py``.

    Attributes
    ----------
    nms_iou_threshold : float
        IoU above which the less confident of two boxes is removed, in ``[0, 1]``.
    is_nms_class_agnostic : bool
        Whether boxes of different classes remove each other too.
    input_normalization : YoloxNormalization
        Pixel values the weights were trained on.
    architecture : YoloxArchitecture | None
        Size of the network of a checkpoint, which needs it; None for ONNX files, which hold the network.

    Raises
    ------
    ValueError
        If ``nms_iou_threshold`` is outside ``[0, 1]`` or a side of the input is not a multiple of 32, the largest
        stride of the network.
    """

    nms_iou_threshold: float = 0.45
    is_nms_class_agnostic: bool = True
    input_normalization: YoloxNormalization = YoloxNormalization.RAW_BGR
    architecture: YoloxArchitecture | None = None

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.input_width % 32 or self.input_height % 32:
            raise ValueError(f"input sides must be multiples of 32. got {self.input_width}x{self.input_height}")
        if not 0.0 <= self.nms_iou_threshold <= 1.0:
            raise ValueError(f"nms_iou_threshold must be in [0, 1]. got {self.nms_iou_threshold}")

    @classmethod
    @override
    def from_settings(cls, settings: DetectorSettings) -> Self:
        """
        Build the parameters of settings, whose weights and runtime must suit each other.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``backend: yolox``.

        Returns
        -------
        Self
            The parameters.

        Raises
        ------
        TypeError
            If a parameter has a value of another type.
        ValueError
            As ``ModelParameters.from_settings``, or if ``runtime`` is ``pytorch`` for an ONNX file or without
            ``architecture``, or another one with it.
        """
        parameters: Self = super().from_settings(settings)
        if settings.execution.runtime is not RuntimeKind.PYTORCH:
            if parameters.architecture is not None:
                raise ValueError("architecture is for checkpoints, run with runtime pytorch; ONNX files hold theirs.")
            return parameters
        name: str = settings.weights.name
        is_onnx_file: bool = (
            DETECTION_WEIGHTS.get(name).weight_format is WeightFormat.ONNX
            if name in DETECTION_WEIGHTS
            else PurePath(name).suffix == ".onnx"
        )
        if is_onnx_file:
            raise ValueError(f"{name} is an ONNX file; set runtime to onnx or triton.")
        if parameters.architecture is None:
            raise ValueError("a checkpoint does not name its size; set architecture in parameters.")
        return parameters
