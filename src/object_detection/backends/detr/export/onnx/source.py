from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from dataclass_initializer import DataclassInitializer
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers import PreTrainedModel
from transformers.image_processing_utils import BaseImageProcessor

from .....settings.detector import DetectorSettings
from ....weights import DETECTION_WEIGHTS
from ...family import DetrFamily
from ...label_columns import DetrLabelColumns
from ...module import DetrModule
from ...parameters import DetrParameters
from ..manifest import DetrExportManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class DetrOnnxSource(OnnxCheckpointSource[DetrExportManifest]):
    """
    What ``DetectorExporter`` exports of a DETR checkpoint: one model, its configuration and its image processor.

    The model is ``DetrModule``, the module PyTorch runs, traced on blank images the checkpoint's processor prepares.
    Checkpoints resizing every image to one size are exported with that input size; checkpoints keeping the aspect
    ratio (DETR, Conditional DETR, YOLOS) with dynamic height and width too.

    Only the families whose ``transformers`` implementation traces with a dynamic batch and runs in ONNX Runtime with
    the results of PyTorch are exported. RT-DETR fixes the batch size while tracing (``len`` of a tensor), D-FINE and
    RT-DETRv2 use ``aten._is_all_true``, which has no ONNX function, Deformable DETR fixes the input size, and DAB-DETR
    boxes differ from PyTorch after export.

    Attributes
    ----------
    family : DetrFamily
        Family of the checkpoint.
    source_weights : str
        ``weights.name`` of the settings that name the checkpoint.
    processor : BaseImageProcessor
        Image processor of the checkpoint.
    model : PreTrainedModel
        Model of the checkpoint.
    """

    EXPORTABLE_FAMILIES: ClassVar[frozenset[DetrFamily]] = frozenset(
        {
            DetrFamily.RF_DETR,
            DetrFamily.LW_DETR,
            DetrFamily.DETR,
            DetrFamily.CONDITIONAL_DETR,
            DetrFamily.YOLOS,
        }
    )
    PROBE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((96, 64), (64, 96))
    BATCH_SIZE: ClassVar[int] = 2
    DETECTOR_ROLE: ClassVar[str] = "detector"

    family: DetrFamily
    source_weights: str
    processor: BaseImageProcessor
    model: PreTrainedModel

    @classmethod
    def load(cls, settings: DetectorSettings, model_downloader: ModelDownloader) -> DetrOnnxSource:
        """
        Load the checkpoint ``settings.weights`` names.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``backend: detr``.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        DetrOnnxSource
            Loaded checkpoint.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the parameters are invalid, the family cannot be exported, the checkpoint belongs to another family, or
            its labels do not match ``dataset_class_set``, so that the export could not be loaded either.
        """
        parameters: DetrParameters = DataclassInitializer.build(DetrParameters, settings.parameters)
        if parameters.family not in cls.EXPORTABLE_FAMILIES:
            raise ValueError(
                f"{parameters.family} detectors cannot be exported to ONNX. "
                + f"exportable: {sorted(family.value for family in cls.EXPORTABLE_FAMILIES)}"
            )
        location: TransformersLocation = model_downloader.locate(DETECTION_WEIGHTS, settings.weights)
        loader: TransformersLoader = TransformersLoader(location.keywords, is_pickle_allowed=location.is_pickle_allowed)
        configuration: Mapping[str, object] = loader.load_configuration()
        parameters.family.check_configuration(configuration)
        DetrLabelColumns.from_configuration(configuration, settings.dataset_class_set)
        return cls(
            family=parameters.family,
            source_weights=settings.weights.name,
            processor=loader.load_image_processor(),
            model=loader.load_model(parameters.family.model_class),
        )

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        """
        Detector, with every axis dynamic that the image processor varies.

        Returns
        -------
        dict[str, OnnxModelSource]
            The model, under ``DETECTOR_ROLE``.
        """
        probes: list[torch.Tensor] = [self._pixels(size, 1) for size in self.PROBE_IMAGE_SIZES]
        is_fixed_size: bool = len({tuple(probe.shape) for probe in probes}) == 1
        axes: dict[int, str] = {0: "batch"} if is_fixed_size else {0: "batch", 2: "height", 3: "width"}
        return {
            self.DETECTOR_ROLE: OnnxModelSource(
                module=DetrModule(self.model.float().cpu()),
                example_inputs={DetrModule.PIXEL_VALUES: self._pixels(self.PROBE_IMAGE_SIZES[0], self.BATCH_SIZE)},
                output_names=DetrModule.OUTPUT_NAMES,
                dynamic_axes={DetrModule.PIXEL_VALUES: axes},
            )
        }

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save the configuration and the image processor, which the detector of the export reads.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        runtime : RuntimeKind
            Runtime the model was exported for.
        model_names : Mapping[str, str]
            Name to record of the model, by role.
        """
        self.model.config.save_pretrained(directory)
        self.processor.save_pretrained(directory)

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> DetrExportManifest:
        """
        Record the family and the weights.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the model was exported for.
        model_names : Mapping[str, str]
            Name to record of the model, by role.

        Returns
        -------
        DetrExportManifest
            Manifest of the export.
        """
        return DetrExportManifest(
            family=self.family,
            source_weights=self.source_weights,
            runtime=runtime,
            detector=model_names[self.DETECTOR_ROLE],
        )

    def _pixels(self, size: tuple[int, int], count: int) -> torch.Tensor:
        images: list[Image.Image] = [Image.new("RGB", size) for _ in range(count)]
        pixel_values: torch.Tensor = self.processor(images=images, return_tensors="pt", device=None)[
            DetrModule.PIXEL_VALUES
        ]
        return pixel_values
