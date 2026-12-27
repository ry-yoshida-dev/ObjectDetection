from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, override

import numpy as np
import torch
from array_type import Int64Array
from geometry import Box2DFormat, Boxes2D
from image_size import ImageSize
from inference_engine import HostDownload, HostUpload, Precision, TensorRowGroups, TorchRuntime
from license_kit import UseAssessment
from model_downloader import DownloadedModel, ModelDownloader
from PIL import Image

from ...classes import ClassSet, CustomClass, CustomClasses, DatasetClassSet
from ...detector import ObjectDetector
from ...post_processing import PostProcessing
from ...result.tensors import DetectionTensors, PackedDetectionTensors
from ...settings import DetectorSettings
from ...weights import DETECTION_WEIGHTS
from .library import UltralyticsLibrary
from .parameters import UltralyticsParameters

if TYPE_CHECKING:
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes


class UltralyticsDetector(ObjectDetector):
    """
    Detector of the ``ultralytics`` backend.

    The Ultralytics library does everything from letterboxing to non-maximum suppression, which this class only asks
    for and puts into the result types. Every image fills the whole input size, whatever the others of its batch, so
    the detections of an image do not depend on them.
    """

    def __init__(
        self,
        settings: DetectorSettings,
        parameters: UltralyticsParameters,
        model: YOLO,
        *,
        use_assessment: UseAssessment | None = None,
    ) -> None:
        """
        Parameters
        ----------
        settings : DetectorSettings
            Settings of the backend.
        parameters : UltralyticsParameters
            Parameters of the settings.
        model : YOLO
            Loaded model.
        use_assessment : UseAssessment | None
            Assessment of the intended use the weights were loaded for, or None when no use policy was checked.

        Raises
        ------
        ValueError
            If the model does not detect boxes, or its classes are not those of ``settings.dataset_class_set``.
        KeyError
            If ``settings.post_processing`` names a class the class set lacks.
        """
        super().__init__(settings, use_assessment=use_assessment)
        if model.task != "detect":
            raise ValueError(f"{settings.weights} is a model for the task {model.task}, not for detection.")
        self._parameters: UltralyticsParameters = parameters
        self._model: YOLO = model
        self._class_set: ClassSet = self._classes(model.names, settings.dataset_class_set)
        self._device: torch.device = TorchRuntime(settings.device, settings.precision).device
        self.class_indices_of(settings.post_processing)

    @classmethod
    def load(
        cls, settings: DetectorSettings, parameters: UltralyticsParameters, model_downloader: ModelDownloader
    ) -> UltralyticsDetector:
        """
        Load the file ``settings.weights`` names.

        The library is looked for and the use checked before anything is downloaded.

        Parameters
        ----------
        settings : DetectorSettings
            Weights, runtime, class set, post-processing and batching.
        parameters : UltralyticsParameters
            Parameters of the settings.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        UltralyticsDetector
            Detector with the assessment of the intended use.

        Raises
        ------
        ModuleNotFoundError
            If the extra ``ultralytics`` is not installed.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If ``settings.weights`` is neither catalog weights nor a file.
        """
        model_type: type[YOLO] = UltralyticsLibrary.model_type()
        downloaded: DownloadedModel = model_downloader.resolve(
            DETECTION_WEIGHTS, settings.weights, licensing=settings.weights_license
        )
        return cls(settings, parameters, model_type(downloaded.path), use_assessment=downloaded.assessment)

    @property
    @override
    def class_set(self) -> ClassSet:
        """
        Class set the classes of every detection belong to.

        Returns
        -------
        ClassSet
            The classes of ``dataset_class_set``, else those the file names.
        """
        return self._class_set

    @staticmethod
    def _classes(names: Mapping[int, str], dataset: DatasetClassSet | None) -> ClassSet:
        if dataset is None:
            return CustomClasses(
                tuple(CustomClass(category_id=index, label=names[index]) for index in range(len(names)))
            )
        class_set: ClassSet = dataset.class_type
        mismatches: list[str] = [f"{index}: {name}" for index, name in names.items() if class_set.find(name) != index]
        if mismatches or len(names) != len(class_set):
            raise ValueError(
                f"the {len(names)} classes of the model are not the {len(class_set)} of {dataset}; mismatches: "
                + f"{mismatches[:5]}. Leave dataset_class_set unset for a model trained on its own classes."
            )
        return class_set

    @override
    def _detect_mini_batch(
        self,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> DetectionTensors:
        found: list[Boxes] = [
            result.boxes
            for result in self._model.predict(
                source=self._host_images(images),
                conf=post_processing.confidence_threshold,
                iou=self._parameters.nms_iou_threshold,
                max_det=post_processing.max_detections,
                classes=None if class_indices is None else class_indices.tolist(),
                imgsz=[self._parameters.input_height, self._parameters.input_width],
                rect=False,
                device=str(self._device),
                quantize=16 if self.settings.precision is Precision.FLOAT16 else None,
                verbose=False,
            )
        ]
        confidences: torch.Tensor = torch.cat([boxes.conf for boxes in found]).float()
        counts: list[int] = [len(boxes) for boxes in found]
        detections: PackedDetectionTensors = PackedDetectionTensors(
            boxes=Boxes2D(torch.cat([boxes.xyxy for boxes in found]).float(), Box2DFormat.XYXY),
            confidences=confidences,
            class_indices=torch.cat([boxes.cls for boxes in found]).long(),
            class_set=self._class_set,
            image_sizes=tuple(image_sizes),
            row_groups=TensorRowGroups.from_counts(
                HostUpload.tensor(counts, torch.int64, confidences.device), sum(counts)
            ),
        )
        ranked: PackedDetectionTensors = detections.select(detections.rows_by_confidence())
        return DetectionTensors.from_packed(ranked, post_processing.max_detections)

    @staticmethod
    def _host_images(images: Sequence[Image.Image] | Sequence[torch.Tensor]) -> list[Image.Image]:
        # The library letterboxes on the host and takes tensors only when they are letterboxed already.
        tensors: list[torch.Tensor] = [image.permute(1, 2, 0) for image in images if isinstance(image, torch.Tensor)]
        if tensors:
            return [Image.fromarray(np.asarray(tensor)) for tensor in HostDownload.tensors(tensors)]
        return [image for image in images if isinstance(image, Image.Image)]
