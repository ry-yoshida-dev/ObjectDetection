from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Int64Array
from geometry import Box2DFormat, Boxes2D
from image_size import ImageSize
from inference_engine import ModelRuntime
from model_downloader import ModelDownloader
from PIL import Image

from ...postprocessing import DetectionSelection
from ...preprocessing import Letterbox, PixelNormalization
from ...results.tensors import DetectionTensors
from ...settings.detector import DetectorSettings
from ...settings.post_processing import PostProcessing
from ..detector import ObjectDetector
from ..exported_model import ExportedModel
from .parameters import RtmdetParameters


@dataclass(frozen=True, eq=False, kw_only=True)
class RtmdetDetector(ObjectDetector):
    """
    Detector of the ``rtmdet`` backend.

    The model is one mmdeploy exported, ``end2end.onnx``, which removes overlapping boxes itself. Its thresholds were
    fixed at the export and cannot be changed here: in the packaged weights, boxes overlapping a better one with an IoU
    above 0.5 and boxes scoring below 0.05 are gone, and at most 100 remain (``detail.json`` of the archives). A lower
    ``confidence_threshold`` therefore finds nothing more.

    Images are resized and normalized as the test pipeline of every RTMDet config of mmdetection does, which
    ``pipeline.json`` next to the published models repeats. mmdeploy names the outputs: ``dets`` are boxes in input
    pixels with their scores, (x1, y1, x2, y2, score) of shape (B, N, 5), and ``labels`` their classes, shape (B, N).

    Attributes
    ----------
    parameters : RtmdetParameters
        Parameters of the settings.
    model : ModelRuntime
        The model, from images of shape (B, 3, ``input_height``, ``input_width``) to ``dets`` and ``labels``.

    Raises
    ------
    ValueError
        If the model has other outputs.
    """

    BOXES: ClassVar[str] = "dets"
    LABELS: ClassVar[str] = "labels"
    NORMALIZATION: ClassVar[PixelNormalization] = PixelNormalization(
        is_bgr=True, mean=(103.53, 116.28, 123.675), standard_deviation=(57.375, 57.12, 58.395)
    )

    parameters: RtmdetParameters
    model: ModelRuntime

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if set(self.model.output_names) != {self.BOXES, self.LABELS}:
            raise ValueError(f"the model must return {self.BOXES} and {self.LABELS}. got {self.model.output_names}")

    @property
    @override
    def device(self) -> torch.device:
        """
        Device of the model.

        Returns
        -------
        torch.device
            Where the images are letterboxed and the model takes them.
        """
        return self.model.tensor_device

    @classmethod
    def load(cls, settings: DetectorSettings, model_downloader: ModelDownloader) -> "RtmdetDetector":
        """
        Open the ONNX file ``settings.weights`` names, or the model of the Triton server.

        The use is checked before anything is downloaded.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``backend: rtmdet``.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        RtmdetDetector
            Loaded detector.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the backend cannot run the settings.
        FileNotFoundError
            If ``settings.weights.name`` is neither catalog weights nor a file.
        """
        parameters: RtmdetParameters = RtmdetParameters.from_settings(settings)
        exported: ExportedModel = ExportedModel.open(settings, model_downloader, parameters.triton_model_name)
        return cls(
            settings=settings,
            class_set=parameters.class_set(settings),
            parameters=parameters,
            model=exported.runtime,
            license=exported.license,
        )

    @override
    def _detect_mini_batch(
        self,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> DetectionTensors:
        letterboxes: list[Letterbox] = [self._letterbox(size) for size in image_sizes]
        inputs: torch.Tensor = Letterbox.stack(images, letterboxes, self.parameters.input_size, self.device)
        outputs: dict[str, torch.Tensor] = self.model.run_tensors(
            {self.model.input_names[0]: self.NORMALIZATION.apply(inputs)}
        )
        return DetectionSelection().apply(
            self._candidates(outputs, letterboxes, image_sizes), post_processing, class_indices
        )

    def _letterbox(self, image_size: ImageSize) -> Letterbox:
        scale: float = Letterbox.largest_scale(image_size, self.parameters.input_size)
        width: int = max(1, int(image_size.width * scale + 0.5))
        height: int = max(1, int(image_size.height * scale + 0.5))
        return Letterbox(
            width=width, height=height, scale_x=width / image_size.width, scale_y=height / image_size.height
        )

    def _candidates(
        self, outputs: dict[str, torch.Tensor], letterboxes: Sequence[Letterbox], image_sizes: Sequence[ImageSize]
    ) -> DetectionTensors:
        detections: torch.Tensor = outputs[self.BOXES]
        if detections.ndim != 3 or detections.shape[2] != 5:
            raise ValueError(f"dets must have shape (B, N, 5). got {tuple(detections.shape)}")
        confidences: torch.Tensor = detections[..., 4].float()
        return DetectionTensors(
            boxes=Letterbox.restore(Boxes2D(detections[..., :4], Box2DFormat.XYXY), letterboxes),
            confidences=confidences,
            class_indices=outputs[self.LABELS].long(),
            class_set=self.class_set,
            image_sizes=tuple(image_sizes),
            is_valid=torch.ones_like(confidences, dtype=torch.bool),
        )
