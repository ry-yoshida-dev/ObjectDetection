from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import GraphExporter, GraphExportSettings
from model_downloader import ModelDownloader
from PIL import Image
from transformers import PreTrainedModel
from transformers.image_processing_utils import BaseImageProcessor

from ....settings import DetectorSettings
from ...parameters import DetectorParameters
from ..checkpoint import DetrCheckpointConfig, DetrCheckpointSource
from ..family import DetrFamily
from ..graph import DetrGraph
from ..parameters import DetrParameters
from ..tensor_name import DetrTensorName
from .image_axis import DetrImageAxis
from .manifest import DetrExportManifest


class DetrExporter:
    """
    Exports the graph of a checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server.

    The graph is ``DetrGraph``, the module PyTorch runs, traced on blank images the checkpoint's processor
    prepares. Checkpoints resizing every image to one size get a graph of that input size; checkpoints keeping the
    aspect ratio (DETR, Deformable DETR, YOLOS) get dynamic height and width too. The configuration, processor and a
    ``DetrExportManifest`` are saved in the export directory, which the client keeps in either case.

    Only the families whose ``transformers`` implementation traces with a dynamic batch and runs in ONNX Runtime with
    the results of PyTorch are exported. RT-DETR fixes the batch size while tracing (``len`` of a tensor), D-FINE and
    RT-DETRv2 use ``aten._is_all_true``, which has no ONNX function, Deformable DETR fixes the input size, and DAB-DETR
    boxes differ from PyTorch after export.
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

    def export(
        self,
        settings: DetectorSettings,
        directory: Path,
        export_settings: GraphExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> DetrExportManifest:
        """
        Export the graph of the checkpoint of ``settings``.

        The settings then load the export with ``directory`` as ``weights`` and the exported ``runtime``.

        Parameters
        ----------
        settings : DetectorSettings
            Settings of a ``detr`` checkpoint; ``device`` and ``precision`` are ignored, the graph is float32.
        directory : Path
            Directory to write; created when missing. A Triton model repository goes into its
            ``DetrExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : GraphExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        DetrExportManifest
            Manifest saved with the graph.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the settings are for another backend or their ``runtime`` is not ``PYTORCH``, the family cannot be
            exported, the checkpoint belongs to another family, or the Triton model name is not a valid directory name.
        """
        parameters: DetectorParameters = settings.backend_parameters
        if not isinstance(parameters, DetrParameters):
            raise ValueError(f"{type(self).__name__} exports checkpoints of the detr backend. got {settings.backend}")
        settings.check_exportable()
        if parameters.family not in self.EXPORTABLE_FAMILIES:
            raise ValueError(
                f"{parameters.family} detectors cannot be exported to ONNX. "
                + f"exportable: {sorted(family.value for family in self.EXPORTABLE_FAMILIES)}"
            )
        source: DetrCheckpointSource = DetrCheckpointSource.resolve(
            settings, parameters, ModelDownloader() if model_downloader is None else model_downloader
        )
        DetrCheckpointConfig.read(source).validate(parameters.family)
        graphs: GraphExporter = (GraphExportSettings() if export_settings is None else export_settings).exporter(
            directory, settings.weights
        )
        processor: BaseImageProcessor = source.load_processor()
        model: PreTrainedModel = source.load_model()
        probes: list[torch.Tensor] = [self._pixels(processor, size, 1) for size in self.PROBE_IMAGE_SIZES]
        is_fixed_size: bool = len({tuple(probe.shape) for probe in probes}) == 1
        axes: list[DetrImageAxis] = [DetrImageAxis.BATCH] if is_fixed_size else list(DetrImageAxis)
        dynamic_axes: dict[int, str] = {axis.value: axis.name.lower() for axis in axes}
        example: torch.Tensor = self._pixels(processor, self.PROBE_IMAGE_SIZES[0], self.BATCH_SIZE)
        detector: str = graphs.export(
            self.DETECTOR_ROLE,
            DetrGraph(model.float().cpu()).eval(),
            {DetrGraph.INPUT_NAMES[0]: example},
            DetrGraph.OUTPUT_NAMES,
            {DetrGraph.INPUT_NAMES[0]: dynamic_axes},
        )
        model.config.save_pretrained(directory)
        processor.save_pretrained(directory)
        manifest: DetrExportManifest = DetrExportManifest(
            family=parameters.family,
            source_weights=settings.weights,
            runtime=graphs.runtime,
            detector=detector,
        )
        manifest.write(directory)
        return manifest

    @staticmethod
    def _pixels(processor: BaseImageProcessor, size: tuple[int, int], count: int) -> torch.Tensor:
        images: list[Image.Image] = [Image.new("RGB", size) for _ in range(count)]
        pixel_values: torch.Tensor = processor(images=images, return_tensors="pt", device=None)[
            DetrTensorName.PIXEL_VALUES
        ]
        return pixel_values
