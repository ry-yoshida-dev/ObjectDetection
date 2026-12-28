from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import override

import torch
from array_type import Int64Array
from dataclass_initializer import DataclassInitializer
from image_tools import ImageSize
from inference_engine import ModelRuntime, Precision, RuntimeKind, TorchDevicePlacement, TorchModelRuntime
from license_kit import LicenseExpression
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers.image_processing_utils import BaseImageProcessor

from ...results.tensors import PaddedDetectionTensors
from ...settings.detector import DetectorSettings
from ...settings.post_processing import PostProcessing
from ..detector import ObjectDetector
from ..weights import DETECTION_WEIGHTS
from .export import ExportedDetrModels
from .family import DetrFamily
from .label_columns import DetrLabelColumns
from .module import DetrModule
from .parameters import DetrParameters
from .pixel_batch import DetrPixelBatch
from .query_decoder import DetrQueryDecoder


@dataclass(frozen=True, eq=False, kw_only=True)
class DetrDetector(ObjectDetector):
    """
    Detector of the ``detr`` backend: runs a checkpoint of any ``DetrFamily``, or its export, on any model runtime.

    The checkpoint's image processor prepares each image, on the device the PyTorch model runs on (else where the
    images are), a ``ModelRuntime`` (PyTorch, ONNX Runtime or Triton) scores every query through ``run_tensors``, so
    its outputs stay on the device the runtime leaves them on, and a ``DetrQueryDecoder`` maps the scores onto the label
    set on that device. The families share this path: they differ only in processor settings, read from the
    checkpoint, and in how classes are scored, by sigmoid or softmax.

    Attributes
    ----------
    processor : BaseImageProcessor
        Image processor of the checkpoint.
    model : ModelRuntime
        Model from ``pixel_values`` to ``logits`` and ``pred_boxes``, as ``DetrModule`` defines it.
    decoder : DetrQueryDecoder
        Decoder of these outputs into the classes of ``class_set``.

    Raises
    ------
    ValueError
        If the model has other inputs or outputs.
    """

    processor: BaseImageProcessor
    model: ModelRuntime
    decoder: DetrQueryDecoder

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.model.input_names != DetrModule.INPUT_NAMES or self.model.output_names != DetrModule.OUTPUT_NAMES:
            raise ValueError(
                f"the model must map {DetrModule.INPUT_NAMES} to {DetrModule.OUTPUT_NAMES}. "
                + f"got {self.model.input_names} to {self.model.output_names}"
            )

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
    def load(cls, settings: DetectorSettings, model_downloader: ModelDownloader) -> "DetrDetector":
        """
        Load the checkpoint of ``settings.weights`` with ``runtime`` ``PYTORCH``, else the export directory it names.

        The use is checked before anything is downloaded, for an export against the licensing of the checkpoint it was
        made from; the configuration is checked before the weights are loaded, from safetensors files unless
        ``weights.is_pickle_allowed``.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``backend: detr``.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        DetrDetector
            Loaded detector.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the parameters are invalid, the family cannot run in ``precision``, the checkpoint or export is of
            another family, the export was made for another runtime, the labels do not match ``dataset_class_set``, or a
            license or a revision is given for a catalog checkpoint or its export.
        OSError
            If the checkpoint cannot be found or has no weights in a form that may be read.
        """
        parameters: DetrParameters = DataclassInitializer.build(DetrParameters, settings.parameters)
        exported_models: ExportedDetrModels | None = None
        license: LicenseExpression
        loader: TransformersLoader
        if settings.execution.runtime is RuntimeKind.PYTORCH:
            if parameters.family is DetrFamily.DAB_DETR and settings.execution.precision is not Precision.FLOAT32:
                # DabDetrModel of transformers creates its queries in float32 whatever the dtype of its weights.
                raise ValueError(f"{parameters.family} only runs in float32. got {settings.execution.precision}")
            location: TransformersLocation = model_downloader.locate(DETECTION_WEIGHTS, settings.weights)
            license = location.license
            loader = TransformersLoader(location.keywords, is_pickle_allowed=location.is_pickle_allowed)
        else:
            exported_models = cls._read_exported_models(settings, parameters)
            license = model_downloader.check_use(
                DETECTION_WEIGHTS, replace(settings.weights, name=exported_models.source_weights)
            )
            loader = TransformersLoader(model_downloader.hub_settings.pretrained_keywords(settings.weights.name))
        configuration: Mapping[str, object] = loader.load_configuration()
        parameters.family.check_configuration(configuration)
        label_columns: DetrLabelColumns = DetrLabelColumns.from_configuration(configuration, settings.dataset_class_set)
        processor: BaseImageProcessor = loader.load_image_processor()
        model: ModelRuntime
        if exported_models is None:
            model = TorchModelRuntime(
                DetrModule(loader.load_model(parameters.family.model_class)),
                TorchDevicePlacement(settings.execution.device, settings.execution.precision),
                DetrModule.INPUT_NAMES,
                DetrModule.OUTPUT_NAMES,
            )
        else:
            model = settings.execution.open_model(Path(settings.weights.name), exported_models.detector)
        return cls(
            settings=settings,
            class_set=label_columns.class_set,
            processor=processor,
            model=model,
            decoder=DetrQueryDecoder(label_columns, is_softmax_scored=parameters.family.is_softmax_scored),
            license=license,
        )

    @staticmethod
    def _read_exported_models(settings: DetectorSettings, parameters: DetrParameters) -> ExportedDetrModels:
        exported_models: ExportedDetrModels = ExportedDetrModels.read(Path(settings.weights.name))
        if exported_models.family is not parameters.family:
            raise ValueError(
                f"{settings.weights.name} was exported from a {exported_models.family} checkpoint, "
                + f"not {parameters.family}."
            )
        exported_models.check_runtime(settings.execution.runtime, Path(settings.weights.name))
        return exported_models

    @override
    def _detect_mini_batch(
        self,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> PaddedDetectionTensors:
        parts: list[PaddedDetectionTensors] = []
        order: list[int] = []
        for batch in DetrPixelBatch.group(self.processor, images, self.device):
            outputs: dict[str, torch.Tensor] = self.model.run_tensors({DetrModule.PIXEL_VALUES: batch.pixel_values})
            parts.append(
                self.decoder.decode(
                    outputs[DetrModule.LOGITS],
                    outputs[DetrModule.PRED_BOXES],
                    [image_sizes[index] for index in batch.image_indices],
                    post_processing,
                    class_indices,
                )
            )
            order.extend(batch.image_indices)
        # Batches follow the processed sizes; the position of every input image in the joined rows restores the order.
        positions: list[int] = sorted(range(len(order)), key=order.__getitem__)
        return PaddedDetectionTensors.concatenate(parts).select_images(positions)
