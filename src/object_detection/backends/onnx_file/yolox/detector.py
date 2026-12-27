from dataclasses import dataclass
from typing import override

import torch
from geometry import Box2DFormat, Boxes2D
from image_size import ImageSize

from ....results.tensors import PackedDetectionTensors
from ....settings.detector import DetectorSettings
from ..detector import OnnxDetector
from ..letterbox import Letterbox
from .grid import YoloxGrid
from .parameters import YoloxParameters


@dataclass(frozen=True, eq=False, kw_only=True)
class YoloxDetector(OnnxDetector[YoloxParameters]):
    """
    Detector of the ``yolox`` backend.

    Images go in as BGR values in ``[0, 255]`` and boxes come out as ``preproc`` and ``demo_postprocess`` of the YOLOX
    repository define them. A grid cell reports its best class only, with the product of objectness and class score
    as confidence.
    """

    @classmethod
    @override
    def _parameters_of(cls, settings: DetectorSettings) -> YoloxParameters:
        return YoloxParameters.from_settings(settings)

    @override
    def _letterbox(self, image_size: ImageSize) -> Letterbox:
        scale: float = Letterbox.largest_scale(image_size, self.parameters.input_size)
        return Letterbox(
            width=max(1, int(image_size.width * scale)),
            height=max(1, int(image_size.height * scale)),
            scale_x=scale,
            scale_y=scale,
        )

    @override
    def _normalize(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs.flip(1)

    @override
    def _decode(self, outputs: dict[str, torch.Tensor]) -> tuple[Boxes2D[torch.Tensor], torch.Tensor, torch.Tensor]:
        (predictions,) = outputs.values()
        grid: YoloxGrid = YoloxGrid(self.parameters.input_size)
        expected: tuple[int, int] = (grid.cell_count, 5 + len(self.class_set))
        if predictions.ndim != 3 or tuple(predictions.shape[1:]) != expected:
            raise ValueError(
                f"for {self.parameters.input_size} and {len(self.class_set)} classes the model must return shape "
                + f"(B, {expected[0]}, {expected[1]}). got {tuple(predictions.shape)}"
            )
        class_scores, classes = predictions[..., 5:].max(2)
        return (
            Boxes2D(grid.decode(predictions[..., :4]), Box2DFormat.CXCYWH),
            predictions[..., 4] * class_scores,
            classes,
        )

    @override
    def _suppress(self, detections: PackedDetectionTensors) -> PackedDetectionTensors:
        return detections.select(
            detections.rows_after_suppression(
                self.parameters.nms_iou_threshold, is_class_agnostic=self.parameters.is_nms_class_agnostic
            )
        )
