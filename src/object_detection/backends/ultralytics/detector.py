from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, override

import numpy as np
import torch
from array_type import Int64Array
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from inference_engine import HostDownloader, HostUploader, Precision, RuntimeKind, TensorRowGroups, TorchDevicePlacement
from model_downloader import DownloadedModel, ModelDownloader
from PIL import Image

from ...classes import ClassSet, CustomClass, CustomClasses, DatasetClassSet
from ...results.tensors import PackedDetectionTensors, PaddedDetectionTensors
from ...settings.detector import DetectorSettings
from ...settings.post_processing import PostProcessing
from ..detector import ObjectDetector
from ..weights import DETECTION_WEIGHTS
from .importer import UltralyticsImporter
from .parameters import UltralyticsParameters

if TYPE_CHECKING:
    from ultralytics import YOLO
    from ultralytics.engine.results import Boxes


@dataclass(frozen=True, eq=False, kw_only=True)
class UltralyticsDetector(ObjectDetector):
    """
    Detector of the ``ultralytics`` backend.

    The Ultralytics library does everything from letterboxing to non-maximum suppression, which this class only asks
    for and puts into the result types. Every image fills the whole input size, whatever the others of its batch, so
    the detections of an image do not depend on them.

    Attributes
    ----------
    parameters : UltralyticsParameters
        Parameters of the settings.
    model : YOLO
        Loaded model.
    runtime : TorchDevicePlacement
        Device the library runs the model on.
    """

    parameters: UltralyticsParameters
    model: YOLO
    runtime: TorchDevicePlacement

    @property
    @override
    def device(self) -> torch.device:
        """
        The CPU, since the library prepares the images on the host, whatever device the model runs on.

        Returns
        -------
        torch.device
            The CPU.
        """
        return torch.device("cpu")

    @classmethod
    def load(cls, settings: DetectorSettings, model_downloader: ModelDownloader) -> UltralyticsDetector:
        """
        Load the file ``settings.weights`` names.

        The library is looked for and the use checked before anything is downloaded.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``backend: ultralytics``.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        UltralyticsDetector
            Loaded detector.

        Raises
        ------
        ValueError
            If the backend cannot run the settings, the model does not detect boxes, an ONNX file takes images of
            another size than the parameters say, or its classes are not those of ``settings.dataset_class_set``.
        ModuleNotFoundError
            If the extra ``ultralytics`` is not installed.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If ``settings.weights.name`` is neither catalog weights nor a file.
        """
        parameters: UltralyticsParameters = UltralyticsParameters.from_settings(settings)
        model_type: type[YOLO] = UltralyticsImporter.model_type()
        downloaded: DownloadedModel = model_downloader.resolve(DETECTION_WEIGHTS, settings.weights)
        if settings.execution.runtime is RuntimeKind.ONNX:
            cls._check_input_size(downloaded.path, parameters)
        model: YOLO = model_type(downloaded.path)
        if model.task != "detect":
            raise ValueError(f"{settings.weights.name} is a model for the task {model.task}, not for detection.")
        return cls(
            settings=settings,
            class_set=cls._classes(model.names, settings.dataset_class_set),
            parameters=parameters,
            model=model,
            runtime=TorchDevicePlacement(settings.execution.device, settings.execution.precision),
            license=downloaded.license,
        )

    @staticmethod
    def _check_input_size(path: Path, parameters: UltralyticsParameters) -> None:
        # The library runs a file of a fixed size at that size without a word, whatever size it is asked for.
        import onnx

        wanted: tuple[int, int] = (parameters.input_height, parameters.input_width)
        # The images are the first input; old files list their weights after it. A side the file leaves open is 0.
        for images in onnx.load(path, load_external_data=False).graph.input[:1]:
            fixed: list[int] = [side.dim_value for side in images.type.tensor_type.shape.dim[2:4]]
            if len(fixed) == 2 and any(side not in (0, asked) for side, asked in zip(fixed, wanted, strict=True)):
                raise ValueError(
                    f"{path.name} only takes images of height {fixed[0]} and width {fixed[1]}; set input_height and "
                    + f"input_width to them. got {parameters.input_height} and {parameters.input_width}"
                )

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
    ) -> PaddedDetectionTensors:
        found: list[Boxes] = [
            result.boxes
            for result in self.model.predict(
                source=self._host_images(images),
                conf=post_processing.confidence_threshold,
                iou=self.parameters.nms_iou_threshold,
                max_det=post_processing.max_detections,
                classes=None if class_indices is None else class_indices.tolist(),
                imgsz=[self.parameters.input_height, self.parameters.input_width],
                rect=False,
                device=str(self.runtime.device),
                quantize=16 if self.settings.execution.precision is Precision.FLOAT16 else None,
                verbose=False,
            )
        ]
        confidences: torch.Tensor = torch.cat([boxes.conf for boxes in found]).float()
        counts: list[int] = [len(boxes) for boxes in found]
        detections: PackedDetectionTensors = PackedDetectionTensors(
            boxes=Boxes2D(torch.cat([boxes.xyxy for boxes in found]).float(), Box2DFormat.XYXY),
            confidences=confidences,
            class_indices=torch.cat([boxes.cls for boxes in found]).long(),
            class_set=self.class_set,
            image_sizes=tuple(image_sizes),
            row_groups=TensorRowGroups.from_counts(
                HostUploader.tensor(counts, torch.int64, confidences.device), sum(counts)
            ),
        )
        # A box the library clipped to nothing was outside the image.
        visible: PackedDetectionTensors = detections.select(detections.boxes.is_valid().nonzero().squeeze(1))
        ranked: PackedDetectionTensors = visible.select(visible.rows_by_confidence())
        return PaddedDetectionTensors.from_packed(ranked, post_processing.max_detections)

    @staticmethod
    def _host_images(images: Sequence[Image.Image] | Sequence[torch.Tensor]) -> list[Image.Image]:
        # The library letterboxes on the host and takes tensors only when they are letterboxed already. It turns images
        # with an EXIF orientation, which would give boxes of the turned image, so they are handed over without one.
        tensors: list[torch.Tensor] = [image.permute(1, 2, 0) for image in images if isinstance(image, torch.Tensor)]
        if tensors:
            return [Image.fromarray(np.asarray(tensor)) for tensor in HostDownloader.tensors(tensors)]
        return [Image.fromarray(np.asarray(image)) for image in images if isinstance(image, Image.Image)]
