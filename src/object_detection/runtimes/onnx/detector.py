from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Self, override

import torch
from array_type import Int64Array
from geometry import Box2DFormat, Boxes2D
from image_size import ImageSize
from inference_engine import HostUpload, ModelRuntime, RuntimeKind
from license_kit import UseAssessment
from model_downloader import DownloadedModel, ModelDownloader
from PIL import Image

from ...classes import ClassSet
from ...detector import ObjectDetector
from ...post_processing import PostProcessing
from ...result.tensors import DetectionTensors, PackedDetectionTensors
from ...settings import DetectorSettings
from ...weights import DETECTION_WEIGHTS
from .letterbox import Letterbox
from .parameters import OnnxParameters


class OnnxDetector[ParametersT: OnnxParameters](ObjectDetector):
    """
    Base of the detectors that run a published ONNX file taking letterboxed images.

    It opens the model, letterboxes the images, maps the boxes back to them and keeps the best detections. A backend
    says how its model expects the pixels (``_letterbox``, ``_normalize``), reads its outputs (``_decode``) and, when
    the model does not do it itself, removes overlapping boxes (``_suppress``).

    Every step but the suppression runs on the device the model returns its outputs on.
    """

    def __init__(
        self,
        settings: DetectorSettings,
        parameters: ParametersT,
        model: ModelRuntime,
        *,
        use_assessment: UseAssessment | None = None,
    ) -> None:
        """
        Parameters
        ----------
        settings : DetectorSettings
            Settings of the backend.
        parameters : ParametersT
            Parameters of the settings.
        model : ModelRuntime
            The model, taking images of shape (B, 3, ``input_height``, ``input_width``) as its only input.
        use_assessment : UseAssessment | None
            Assessment of the intended use the weights were loaded for, or None when no use policy was checked.

        Raises
        ------
        ValueError
            If the model takes more than one input.
        KeyError
            If ``settings.post_processing`` names a class the class set lacks.
        """
        super().__init__(settings, use_assessment=use_assessment)
        if len(model.input_names) != 1:
            raise ValueError(f"the model must take images as its only input. got {model.input_names}")
        self._parameters: ParametersT = parameters
        self._model: ModelRuntime = model
        self._class_set: ClassSet = parameters.class_set(settings)
        self._input_size: ImageSize = ImageSize(width=parameters.input_width, height=parameters.input_height)
        self.class_indices_of(settings.post_processing)

    @classmethod
    def load(cls, settings: DetectorSettings, parameters: ParametersT, model_downloader: ModelDownloader) -> Self:
        """
        Open the ONNX file ``settings.weights`` names, or the model of the Triton server.

        The use is checked before anything is downloaded.

        Parameters
        ----------
        settings : DetectorSettings
            Weights, runtime, class set, post-processing and batching.
        parameters : ParametersT
            Parameters of the settings.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        Self
            Detector with the assessment of the intended use.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If ``settings.weights`` is neither catalog weights nor a file.
        """
        if settings.runtime is RuntimeKind.TRITON:
            use_assessment: UseAssessment | None = model_downloader.assess(
                DETECTION_WEIGHTS, settings.weights, licensing=settings.weights_license
            )
            model: ModelRuntime = settings.open_model(Path(), str(parameters.triton_model_name))
            return cls(settings, parameters, model, use_assessment=use_assessment)
        file: DownloadedModel = model_downloader.resolve(
            DETECTION_WEIGHTS, settings.weights, licensing=settings.weights_license
        )
        return cls(
            settings,
            parameters,
            settings.open_model(file.path.parent, file.path.name),
            use_assessment=file.assessment,
        )

    @property
    @override
    def class_set(self) -> ClassSet:
        """
        Class set the classes of every detection belong to.

        Returns
        -------
        ClassSet
            The classes of ``dataset_class_set``, else those ``class_names`` of the parameters lists.
        """
        return self._class_set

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
        inputs: torch.Tensor = Letterbox.stack(images, letterboxes, self._input_size, self._model.tensor_device)
        outputs: dict[str, torch.Tensor] = self._model.run_tensors(
            {self._model.input_names[0]: self._normalize(inputs)}
        )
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
            class_set=self._class_set,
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
