from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self, override

import torch
from array_type import Int64Array
from geometry import Box2DFormat, Boxes2D
from image_size import ImageSize
from inference_engine import HostUpload, ModelRuntime, RuntimeKind
from license_kit import LicenseExpression
from model_downloader import DownloadedModel, ModelDownloader
from PIL import Image

from ...results.tensors import DetectionTensors, PackedDetectionTensors
from ...settings.detector import DetectorSettings
from ...settings.post_processing import PostProcessing
from ..detector import ObjectDetector
from ..weights import DETECTION_WEIGHTS
from .letterbox import Letterbox
from .parameters import OnnxParameters


@dataclass(frozen=True, eq=False, kw_only=True)
class OnnxDetector[ParametersT: OnnxParameters](ObjectDetector):
    """
    Base of the detectors that run a published ONNX file taking letterboxed images.

    It opens the model, letterboxes the images, maps the boxes back to them and keeps the best detections. A backend
    says how its model expects the pixels (``_letterbox``, ``_normalize``), reads its outputs (``_decode``) and, when
    the model does not do it itself, removes overlapping boxes (``_suppress``).

    Every step but the suppression runs on the device the model returns its outputs on.

    Attributes
    ----------
    parameters : ParametersT
        Parameters of the settings.
    model : ModelRuntime
        The model, taking images of shape (B, 3, ``input_height``, ``input_width``) as its only input.

    Raises
    ------
    ValueError
        If the model takes more than one input.
    """

    parameters: ParametersT
    model: ModelRuntime

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.model.input_names) != 1:
            raise ValueError(f"the model must take images as its only input. got {self.model.input_names}")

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
    def load(cls, settings: DetectorSettings, model_downloader: ModelDownloader) -> Self:
        """
        Open the ONNX file ``settings.weights`` names, or the model of the Triton server.

        The use is checked before anything is downloaded.

        Parameters
        ----------
        settings : DetectorSettings
            Settings of the backend.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        Self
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
        parameters: ParametersT = cls._parameters_of(settings)
        license: LicenseExpression
        model: ModelRuntime
        if settings.execution.runtime is RuntimeKind.TRITON:
            license = model_downloader.check_use(DETECTION_WEIGHTS, settings.weights)
            model = settings.execution.open_model(Path(), str(parameters.triton_model_name))
        else:
            file: DownloadedModel = model_downloader.resolve(DETECTION_WEIGHTS, settings.weights)
            license = file.license
            model = settings.execution.open_model(file.path.parent, file.path.name)
        return cls(
            settings=settings,
            class_set=parameters.class_set(settings),
            parameters=parameters,
            model=model,
            license=license,
        )

    @classmethod
    @abstractmethod
    def _parameters_of(cls, settings: DetectorSettings) -> ParametersT:
        """
        Build and check the parameters of the backend.
        """

    @abstractmethod
    def _letterbox(self, image_size: ImageSize) -> Letterbox:
        """
        Place an image in the input as the training code of the model does.
        """

    @abstractmethod
    def _normalize(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Turn RGB values in ``[0, 255]`` of shape (B, 3, H, W) into what the model takes.
        """

    @abstractmethod
    def _decode(self, outputs: dict[str, torch.Tensor]) -> tuple[Boxes2D[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Read the outputs: boxes in input pixels, shape (B, N, 4), with the confidence and the class index of each,
        shape (B, N).
        """

    def _suppress(self, detections: PackedDetectionTensors) -> PackedDetectionTensors:
        """
        Remove overlapping boxes; as it stands, for models that have done so themselves, keep every one.
        """
        return detections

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
        outputs: dict[str, torch.Tensor] = self.model.run_tensors({self.model.input_names[0]: self._normalize(inputs)})
        input_boxes, confidences, classes = self._decode(outputs)
        device: torch.device = confidences.device
        scales: torch.Tensor = HostUpload.tensor(
            [[box.scale_x, box.scale_y, box.scale_x, box.scale_y] for box in letterboxes], torch.float32, device
        )
        boxes: Boxes2D[torch.Tensor] = Boxes2D(
            input_boxes.to_format(Box2DFormat.XYXY).float() / scales.unsqueeze(1), Box2DFormat.XYXY
        )
        is_kept: torch.Tensor = (confidences >= post_processing.confidence_threshold) & boxes.is_valid()
        if class_indices is not None:
            is_kept &= torch.isin(classes, HostUpload.tensor(class_indices, torch.int64, device))
        candidates: DetectionTensors = DetectionTensors(
            boxes=boxes,
            confidences=confidences.float(),
            class_indices=classes,
            class_set=self.class_set,
            image_sizes=tuple(image_sizes),
            is_valid=is_kept,
        )
        detections: PackedDetectionTensors = self._suppress(candidates.pack(candidates.valid_rows()))
        ranked: PackedDetectionTensors = detections.select(detections.rows_by_confidence())
        best: DetectionTensors = DetectionTensors.from_packed(ranked, post_processing.max_detections)
        sides: torch.Tensor = HostUpload.tensor(
            [[size.width, size.height] for size in image_sizes], torch.float32, device
        )
        clipped: Boxes2D[torch.Tensor] = best.boxes.clipped(sides[:, :1], sides[:, 1:])
        return replace(best, boxes=clipped, is_valid=best.is_valid & clipped.is_valid())
