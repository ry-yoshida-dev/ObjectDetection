from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, override

import torch
from array_type import Int64Array
from data_scaler import FixedStandardizer
from geometry import Box2DFormat, Boxes2D
from image_tools import ContentPosition, ImageSize, PaddedResizer, SizeRounding
from inference_engine import ModelRuntime
from model_downloader import ModelDownloader
from PIL import Image

from ...postprocessing import BoxRestorer, DetectionSelector
from ...results.tensors import PaddedDetectionTensors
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

    Images are resized and standardized as the test pipeline of every RTMDet config of mmdetection does, which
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
    STANDARDIZATION: ClassVar[FixedStandardizer] = FixedStandardizer(
        mean=(103.53, 116.28, 123.675), standard_deviation=(57.375, 57.12, 58.395)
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
            Where the images are resized and the model takes them.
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
            If the backend cannot run the settings, or the ONNX file has another input size.
        FileNotFoundError
            If ``settings.weights.name`` is neither catalog weights nor a file.
        """
        parameters: RtmdetParameters = RtmdetParameters.from_settings(settings)
        exported: ExportedModel = ExportedModel.open(
            settings, model_downloader, parameters.input_size, parameters.triton_model_name
        )
        return cls(
            settings=exported.settings,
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
    ) -> PaddedDetectionTensors:
        inputs: torch.Tensor = self._resizer.resize_batch(images, device=self.device).float()
        outputs: dict[str, torch.Tensor] = self.model.run_tensors(
            {self.model.input_names[0]: self.STANDARDIZATION.transform(inputs.flip(1), axis=1)}
        )
        return DetectionSelector().select(self._candidates(outputs, image_sizes), post_processing, class_indices)

    @cached_property
    def _resizer(self) -> PaddedResizer:
        return PaddedResizer(
            size=self.parameters.input_size,
            border_value=114.0,
            position=ContentPosition.TOP_LEFT,
            rounding=SizeRounding.HALF_UP,
            is_rounding_compensated=True,
        )

    def _candidates(self, outputs: dict[str, torch.Tensor], image_sizes: Sequence[ImageSize]) -> PaddedDetectionTensors:
        detections: torch.Tensor = outputs[self.BOXES]
        if detections.ndim != 3 or detections.shape[2] != 5:
            raise ValueError(f"dets must have shape (B, N, 5). got {tuple(detections.shape)}")
        confidences: torch.Tensor = detections[..., 4].float()
        return PaddedDetectionTensors(
            boxes=BoxRestorer(resizer=self._resizer).restore(
                Boxes2D(detections[..., :4], Box2DFormat.XYXY), image_sizes
            ),
            confidences=confidences,
            class_indices=outputs[self.LABELS].long(),
            class_set=self.class_set,
            image_sizes=tuple(image_sizes),
            is_valid=torch.ones_like(confidences, dtype=torch.bool),
        )
