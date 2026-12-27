from dataclasses import dataclass
from typing import override

from ..parameters import OnnxParameters


@dataclass(frozen=True, kw_only=True)
class YoloxParameters(OnnxParameters):
    """
    Parameters of YOLOX: the ``parameters`` section of ``DetectorSettings`` with ``backend: yolox``.

    The model is one exported by ``tools/export_onnx.py`` of the YOLOX repository without ``--decode_in_inference``, as
    every published one is; it predicts boxes at every grid cell, so overlapping ones are removed here. The defaults
    are those of ``demo/ONNXRuntime/onnx_inference.py``.

    Attributes
    ----------
    nms_iou_threshold : float
        IoU above which the less confident of two boxes is removed, in ``[0, 1]``.
    is_nms_class_agnostic : bool
        Whether boxes of different classes remove each other too.

    Raises
    ------
    ValueError
        If ``nms_iou_threshold`` is outside ``[0, 1]`` or a side of the input is not a multiple of 32, the largest
        stride of the model.
    """

    nms_iou_threshold: float = 0.45
    is_nms_class_agnostic: bool = True

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.input_width % 32 or self.input_height % 32:
            raise ValueError(f"input sides must be multiples of 32. got {self.input_width}x{self.input_height}")
        if not 0.0 <= self.nms_iou_threshold <= 1.0:
            raise ValueError(f"nms_iou_threshold must be in [0, 1]. got {self.nms_iou_threshold}")
