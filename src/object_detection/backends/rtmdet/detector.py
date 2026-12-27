from typing import ClassVar, override

import torch
from geometry import Box2DFormat, Boxes2D
from image_size import ImageSize
from inference_engine import DeviceConstant, ModelRuntime
from license_kit import UseAssessment

from ...runtimes.onnx.detector import OnnxDetector
from ...runtimes.onnx.letterbox import Letterbox
from ...settings import DetectorSettings
from .output_name import RtmdetOutputName
from .parameters import RtmdetParameters


class RtmdetDetector(OnnxDetector[RtmdetParameters]):
    """
    Detector of the ``rtmdet`` backend.

    Images are resized and normalized as the test pipeline of every RTMDet config of mmdetection does, which
    ``pipeline.json`` next to the published models repeats.
    """

    BGR_MEAN: ClassVar[tuple[float, float, float]] = (103.53, 116.28, 123.675)
    BGR_STANDARD_DEVIATION: ClassVar[tuple[float, float, float]] = (57.375, 57.12, 58.395)

    def __init__(
        self,
        settings: DetectorSettings,
        parameters: RtmdetParameters,
        model: ModelRuntime,
        *,
        use_assessment: UseAssessment | None = None,
    ) -> None:
        """
        Parameters
        ----------
        settings : DetectorSettings
            Settings of the ``rtmdet`` backend.
        parameters : RtmdetParameters
            Parameters of the settings.
        model : ModelRuntime
            Model from images to the outputs of ``RtmdetOutputName``.
        use_assessment : UseAssessment | None
            Assessment of the intended use the weights were loaded for, or None when no use policy was checked.

        Raises
        ------
        ValueError
            If the model has other inputs or outputs.
        KeyError
            If ``settings.post_processing`` names a class the label set lacks.
        """
        super().__init__(settings, parameters, model, use_assessment=use_assessment)
        if set(model.output_names) != set(RtmdetOutputName):
            raise ValueError(f"the model must return {[str(n) for n in RtmdetOutputName]}. got {model.output_names}")
        self._mean: DeviceConstant = DeviceConstant(self.BGR_MEAN, (1, 3, 1, 1))
        self._standard_deviation: DeviceConstant = DeviceConstant(self.BGR_STANDARD_DEVIATION, (1, 3, 1, 1))

    @override
    def _letterbox(self, image_size: ImageSize) -> Letterbox:
        scale: float = Letterbox.largest_scale(image_size, self._input_size)
        width: int = max(1, int(image_size.width * scale + 0.5))
        height: int = max(1, int(image_size.height * scale + 0.5))
        return Letterbox(
            width=width, height=height, scale_x=width / image_size.width, scale_y=height / image_size.height
        )

    @override
    def _normalize(self, inputs: torch.Tensor) -> torch.Tensor:
        mean: torch.Tensor = self._mean.on(inputs.device, inputs.dtype)
        return (inputs.flip(1) - mean) / self._standard_deviation.on(inputs.device, inputs.dtype)

    @override
    def _decode(self, outputs: dict[str, torch.Tensor]) -> tuple[Boxes2D[torch.Tensor], torch.Tensor, torch.Tensor]:
        detections: torch.Tensor = outputs[RtmdetOutputName.DETS]
        if detections.ndim != 3 or detections.shape[2] != 5:
            raise ValueError(f"dets must have shape (B, N, 5). got {tuple(detections.shape)}")
        return (
            Boxes2D(detections[..., :4], Box2DFormat.XYXY),
            detections[..., 4],
            outputs[RtmdetOutputName.LABELS].long(),
        )
