from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers import PreTrainedModel
from transformers.image_processing_utils import BaseImageProcessor

from .....settings import DetectorSettings
from .....weights import DETECTION_WEIGHTS
from ...checkpoint import DetrCheckpointConfig
from ...family import DetrFamily
from ...module import DetrModule
from ...parameters import DetrParameters
from ...tensor_name import DetrTensorName
from ..manifest import DetrExportManifest
from .image_axis import DetrImageAxis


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
        ``weights`` of the settings that name the checkpoint.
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
    def load(
        cls, settings: DetectorSettings, parameters: DetrParameters, model_downloader: ModelDownloader
    ) -> DetrOnnxSource:
        """
        Load the checkpoint ``settings.weights`` names.

        Parameters
        ----------
        settings : DetectorSettings
            Weights and their license.
        parameters : DetrParameters
            Family and revision of the weights.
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
            If the family cannot be exported or the checkpoint belongs to another family.
        """
        if parameters.family not in cls.EXPORTABLE_FAMILIES:
            raise ValueError(
                f"{parameters.family} detectors cannot be exported to ONNX. "
                + f"exportable: {sorted(family.value for family in cls.EXPORTABLE_FAMILIES)}"
            )
        location: TransformersLocation = model_downloader.locate(
            DETECTION_WEIGHTS,
            settings.weights,
            licensing=settings.weights_license,
            revision=parameters.revision,
        )
        loader: TransformersLoader = TransformersLoader(location.keywords)
        checkpoint: DetrCheckpointConfig = DetrCheckpointConfig.read(loader)
        checkpoint.validate(parameters.family)
        return cls(
            family=parameters.family,
            source_weights=settings.weights,
            processor=loader.load_image_processor(),
            model=loader.load_model(checkpoint.model_class()),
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
        axes: list[DetrImageAxis] = [DetrImageAxis.BATCH] if is_fixed_size else list(DetrImageAxis)
        (input_name,) = DetrModule.INPUT_NAMES
        return {
            self.DETECTOR_ROLE: OnnxModelSource(
                module=DetrModule(self.model.float().cpu()),
                example_inputs={input_name: self._pixels(self.PROBE_IMAGE_SIZES[0], self.BATCH_SIZE)},
                output_names=DetrModule.OUTPUT_NAMES,
                dynamic_axes={input_name: {axis.value: axis.name.lower() for axis in axes}},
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
            DetrTensorName.PIXEL_VALUES
        ]
        return pixel_values
