from dataclasses import dataclass
from typing import ClassVar, override

import torch
from geometry import Box2DFormat, Boxes2D
from image_size import ImageSize
from inference_engine import DeviceConstant

from ....settings.detector import DetectorSettings
from ..detector import OnnxDetector
from ..letterbox import Letterbox
from ..parameters import OnnxParameters


@dataclass(frozen=True, eq=False, kw_only=True)
class RtmdetDetector(OnnxDetector[OnnxParameters]):
    """
    Detector of the ``rtmdet`` backend.

    The model is one mmdeploy exported, ``end2end.onnx``, which removes overlapping boxes itself. Its thresholds were
    fixed at the export and cannot be changed here: in the packaged weights, boxes overlapping a better one with an IoU
    above 0.5 and boxes scoring below 0.05 are gone, and at most 100 remain (``detail.json`` of the archives). A lower
    ``confidence_threshold`` therefore finds nothing more.

    Images are resized and normalized as the test pipeline of every RTMDet config of mmdetection does, which
    ``pipeline.json`` next to the published models repeats. mmdeploy names the outputs: ``dets`` are boxes in input
    pixels with their scores, (x1, y1, x2, y2, score) of shape (B, N, 5), and ``labels`` their classes, shape (B, N).

    Raises
    ------
    ValueError
        If the model has other outputs.
    """

    BOXES: ClassVar[str] = "dets"
    LABELS: ClassVar[str] = "labels"
    BGR_MEAN: ClassVar[DeviceConstant] = DeviceConstant((103.53, 116.28, 123.675), (1, 3, 1, 1))
    BGR_STANDARD_DEVIATION: ClassVar[DeviceConstant] = DeviceConstant((57.375, 57.12, 58.395), (1, 3, 1, 1))

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if set(self.model.output_names) != {self.BOXES, self.LABELS}:
            raise ValueError(f"the model must return {self.BOXES} and {self.LABELS}. got {self.model.output_names}")

    @classmethod
    @override
    def _parameters_of(cls, settings: DetectorSettings) -> OnnxParameters:
        return OnnxParameters.from_settings(settings)

    @override
    def _letterbox(self, image_size: ImageSize) -> Letterbox:
        scale: float = Letterbox.largest_scale(image_size, self.parameters.input_size)
        width: int = max(1, int(image_size.width * scale + 0.5))
        height: int = max(1, int(image_size.height * scale + 0.5))
        return Letterbox(
            width=width, height=height, scale_x=width / image_size.width, scale_y=height / image_size.height
        )

    @override
    def _normalize(self, inputs: torch.Tensor) -> torch.Tensor:
        mean: torch.Tensor = self.BGR_MEAN.on(inputs.device, inputs.dtype)
        return (inputs.flip(1) - mean) / self.BGR_STANDARD_DEVIATION.on(inputs.device, inputs.dtype)

    @override
    def _decode(self, outputs: dict[str, torch.Tensor]) -> tuple[Boxes2D[torch.Tensor], torch.Tensor, torch.Tensor]:
        detections: torch.Tensor = outputs[self.BOXES]
        if detections.ndim != 3 or detections.shape[2] != 5:
            raise ValueError(f"dets must have shape (B, N, 5). got {tuple(detections.shape)}")
        return (
            Boxes2D(detections[..., :4], Box2DFormat.XYXY),
            detections[..., 4],
            outputs[self.LABELS].long(),
        )
