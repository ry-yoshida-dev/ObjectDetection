from collections.abc import Sequence
from pathlib import Path
from typing import override

import torch
from array_type import Int64Array
from image_size import ImageSize
from inference_engine import ModelRuntime, RuntimeKind, TorchModelRuntime, TorchRuntime
from license_kit import UseAssessment
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers.image_processing_utils import BaseImageProcessor

from ...classes import ClassSet
from ...detector import ObjectDetector
from ...post_processing import PostProcessing
from ...result.tensors import DetectionTensors
from ...settings import DetectorSettings
from ...weights import DETECTION_WEIGHTS
from .checkpoint import DetrCheckpointConfig, DetrLabelColumns
from .class_scoring import DetrClassScoring
from .export import DetrExportManifest
from .module import DetrModule
from .parameters import DetrParameters
from .pixel_batch import DetrPixelBatch
from .query_decoder import DetrQueryDecoder
from .tensor_name import DetrTensorName


class DetrDetector(ObjectDetector):
    """
    Detector of the ``detr`` backend: runs a checkpoint of any ``DetrFamily``, or its export, on any model runtime.

    The checkpoint's image processor prepares each image, on the device the PyTorch model runs on (else where the
    images are), a ``ModelRuntime`` (PyTorch, ONNX Runtime or Triton) scores every query through ``run_tensors``, so
    its outputs stay on the device the runtime leaves them on, and a ``DetrQueryDecoder`` maps the scores onto the label
    set on that device. The families share this path: they differ only in processor settings, read from the
    checkpoint, and in ``DetrClassScoring``.
    """

    def __init__(
        self,
        settings: DetectorSettings,
        processor: BaseImageProcessor,
        model: ModelRuntime,
        label_columns: DetrLabelColumns,
        scoring: DetrClassScoring,
        *,
        use_assessment: UseAssessment | None = None,
    ) -> None:
        """
        Parameters
        ----------
        settings : DetectorSettings
            Settings of the ``detr`` backend.
        processor : BaseImageProcessor
            Image processor of the checkpoint.
        model : ModelRuntime
            Model from ``pixel_values`` to ``logits`` and ``pred_boxes``, as ``DetrModule`` defines it.
        label_columns : DetrLabelColumns
            Class of every classifier column.
        scoring : DetrClassScoring
            How the classifier scores classes.
        use_assessment : UseAssessment | None
            Assessment of the intended use the checkpoint was loaded for, or None when no use policy was checked.

        Raises
        ------
        ValueError
            If the model has other inputs or outputs.
        KeyError
            If ``settings.post_processing`` names a class the class set lacks.
        """
        super().__init__(settings, use_assessment=use_assessment)
        if model.input_names != DetrModule.INPUT_NAMES or model.output_names != DetrModule.OUTPUT_NAMES:
            raise ValueError(
                f"the model must map {DetrModule.INPUT_NAMES} to {DetrModule.OUTPUT_NAMES}. "
                + f"got {model.input_names} to {model.output_names}"
            )
        self._processor: BaseImageProcessor = processor
        self._model: ModelRuntime = model
        self._label_columns: DetrLabelColumns = label_columns
        self._decoder: DetrQueryDecoder = DetrQueryDecoder(scoring, label_columns)
        self._preprocessing_device: torch.device | None = (
            model.runtime.device if isinstance(model, TorchModelRuntime) else None
        )
        self.class_indices_of(settings.post_processing)

    @classmethod
    def load(
        cls, settings: DetectorSettings, parameters: DetrParameters, model_downloader: ModelDownloader
    ) -> "DetrDetector":
        """
        Load the checkpoint of ``settings.weights`` with ``runtime`` ``PYTORCH``, else the export directory it names.

        The use is checked before anything is downloaded, for an export against the licensing of the checkpoint it was
        made from; the configuration is checked before the weights are loaded, only from safetensors files.

        Parameters
        ----------
        settings : DetectorSettings
            Weights, runtime, class set, post-processing and batching.
        parameters : DetrParameters
            Family and revision of the weights.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        DetrDetector
            Detector with the assessment of the intended use.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the checkpoint or export is of another family, the export was made for another runtime, the labels do
            not match ``dataset_class_set``, or ``weights_license`` is given for an export of a catalog checkpoint.
        OSError
            If the checkpoint cannot be found or has no safetensors weights.
        """
        manifest: DetrExportManifest | None = None
        if settings.runtime is not RuntimeKind.PYTORCH:
            manifest = cls._read_manifest(settings, parameters)
        location: TransformersLocation
        if manifest is None:
            location = model_downloader.locate(
                DETECTION_WEIGHTS,
                settings.weights,
                licensing=settings.weights_license,
                revision=parameters.revision,
            )
        else:
            location = TransformersLocation(
                keywords=model_downloader.hub_settings.pretrained_keywords(settings.weights),
                weights=None,
                assessment=model_downloader.assess(
                    DETECTION_WEIGHTS, manifest.source_weights, licensing=settings.weights_license
                ),
            )
        loader: TransformersLoader = TransformersLoader(location.keywords)
        checkpoint: DetrCheckpointConfig = DetrCheckpointConfig.read(loader)
        checkpoint.validate(parameters.family)
        scoring: DetrClassScoring = checkpoint.class_scoring()
        label_columns: DetrLabelColumns = checkpoint.label_columns(settings.dataset_class_set)
        processor: BaseImageProcessor = loader.load_image_processor()
        model: ModelRuntime
        if manifest is None:
            model = TorchModelRuntime(
                DetrModule(loader.load_model(checkpoint.model_class())),
                TorchRuntime(settings.device, settings.precision),
                DetrModule.INPUT_NAMES,
                DetrModule.OUTPUT_NAMES,
            )
        else:
            model = settings.open_model(Path(settings.weights), manifest.detector)
        return cls(settings, processor, model, label_columns, scoring, use_assessment=location.assessment)

    @property
    @override
    def class_set(self) -> ClassSet:
        """
        Class set the classes of every detection belong to.

        Returns
        -------
        ClassSet
            The class set of ``label_columns``.
        """
        return self._label_columns.class_set

    @property
    def label_columns(self) -> DetrLabelColumns:
        """
        Class of every classifier column of the checkpoint.

        Returns
        -------
        DetrLabelColumns
            Columns found for the checkpoint.
        """
        return self._label_columns

    @staticmethod
    def _read_manifest(settings: DetectorSettings, parameters: DetrParameters) -> DetrExportManifest:
        manifest: DetrExportManifest = DetrExportManifest.read(Path(settings.weights))
        if manifest.family is not parameters.family:
            raise ValueError(
                f"{settings.weights} was exported from a {manifest.family} checkpoint, not {parameters.family}."
            )
        manifest.check_runtime(settings.runtime, Path(settings.weights))
        return manifest

    @override
    def _detect_mini_batch(
        self,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> DetectionTensors:
        parts: list[DetectionTensors] = []
        order: list[int] = []
        for batch in DetrPixelBatch.group(self._processor, images, self._preprocessing_device):
            outputs: dict[str, torch.Tensor] = self._model.run_tensors(
                {DetrTensorName.PIXEL_VALUES: batch.pixel_values}
            )
            detections, _ = self._decoder.decode(
                outputs[DetrTensorName.LOGITS],
                outputs[DetrTensorName.PRED_BOXES],
                [image_sizes[index] for index in batch.image_indices],
                post_processing,
                class_indices,
            )
            parts.append(detections)
            order.extend(batch.image_indices)
        # Batches follow the processed sizes; the position of every input image in the joined rows restores the order.
        positions: list[int] = sorted(range(len(order)), key=order.__getitem__)
        return DetectionTensors.concatenate(parts).select_images(positions)
