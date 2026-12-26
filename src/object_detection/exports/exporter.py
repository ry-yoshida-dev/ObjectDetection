from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import (
    GraphDestination,
    GraphExportTarget,
    OnnxExporter,
    OnnxFileTarget,
    RuntimeKind,
    TritonModelConfig,
    TritonModelRepository,
    TritonRepositoryTarget,
)
from model_downloader import ModelDownloader
from PIL import Image
from transformers import PreTrainedModel

from ..backends.detr import CheckpointConfig, CheckpointSource, DetectionGraph, DetectionImageProcessor
from ..options import DetectorBackend
from ..settings import DetectorSettings
from .manifest import DetectorExportManifest


@dataclass(frozen=True)
class DetectorOnnxExporter:
    """
    Exports the graph of a checkpoint to ONNX with a dynamic batch size, as a file for ONNX Runtime or as a model of a
    Triton model repository.

    The graph is ``DetectionGraph``, the module PyTorch runs, traced on blank images the checkpoint's processor
    prepares. Checkpoints resizing every image to one size get a graph of that input size; checkpoints keeping the
    aspect ratio (DETR, Deformable DETR, YOLOS) get dynamic height and width too. The configuration, processor and a
    ``DetectorExportManifest`` are saved in the export directory, which the client keeps in either case.

    Only the families whose ``transformers`` implementation traces with a dynamic batch and runs in ONNX Runtime with
    the results of PyTorch are exported. RT-DETR fixes the batch size while tracing (``len`` of a tensor), D-FINE and
    RT-DETRv2 use ``aten._is_all_true``, which has no ONNX function, Deformable DETR fixes the input size, and DAB-DETR
    boxes differ from PyTorch after export.

    Attributes
    ----------
    exporter : OnnxExporter
        ONNX export options.
    """

    EXPORTABLE_BACKENDS: ClassVar[frozenset[DetectorBackend]] = frozenset(
        {
            DetectorBackend.RF_DETR,
            DetectorBackend.LW_DETR,
            DetectorBackend.DETR,
            DetectorBackend.CONDITIONAL_DETR,
            DetectorBackend.YOLOS,
        }
    )
    PROBE_IMAGE_SIZES: ClassVar[tuple[tuple[int, int], ...]] = ((96, 64), (64, 96))
    BATCH_SIZE: ClassVar[int] = 2
    BATCH_AXIS: ClassVar[str] = "batch"
    HEIGHT_AXIS: ClassVar[str] = "height"
    WIDTH_AXIS: ClassVar[str] = "width"
    DETECTOR_ROLE: ClassVar[str] = "detector"

    exporter: OnnxExporter = field(default_factory=OnnxExporter)

    def export(
        self, settings: DetectorSettings, directory: Path, model_downloader: ModelDownloader
    ) -> DetectorExportManifest:
        """
        Export the graph of the checkpoint of ``settings`` as a file that ONNX Runtime runs.

        Parameters
        ----------
        settings : DetectorSettings
            Backend and checkpoint; ``device`` and ``precision`` are ignored, the graph is float32.
        directory : Path
            Directory to write; created when missing.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and the use policy checked before the weights are loaded.

        Returns
        -------
        DetectorExportManifest
            Manifest saved with the graph.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If ``settings.runtime`` is not ``PYTORCH``, the backend cannot be exported, or the checkpoint belongs to
            another backend.
        """
        source: CheckpointSource = self._source(settings, model_downloader)
        return self._export(settings, source, directory, OnnxFileTarget(directory))

    def export_triton(
        self,
        settings: DetectorSettings,
        directory: Path,
        model_downloader: ModelDownloader,
        model_name_prefix: str | None = None,
        config: TritonModelConfig | None = None,
    ) -> DetectorExportManifest:
        """
        Export the graph of the checkpoint of ``settings`` as a model of a Triton model repository.

        The repository is written to the ``TRITON_REPOSITORY_DIRECTORY`` of ``directory``, to be served by Triton;
        ``directory`` itself, with the configuration, processor and manifest, is what a client loads with ``runtime``
        ``TRITON``.

        Parameters
        ----------
        settings : DetectorSettings
            Backend and checkpoint; ``device`` and ``precision`` are ignored, the graph is float32.
        directory : Path
            Directory to write; created when missing.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and the use policy checked before the weights are loaded.
        model_name_prefix : str | None
            Prefix of the model name, followed by ``_`` and ``DETECTOR_ROLE``; None takes the last component of
            ``settings.weights``.
        config : TritonModelConfig | None
            Serving options of the model; None runs every request as sent.

        Returns
        -------
        DetectorExportManifest
            Manifest saved with the processor, naming the model.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If ``settings.runtime`` is not ``PYTORCH``, the backend cannot be exported, the checkpoint belongs to
            another backend, or the model name is not a valid directory name.
        """
        source: CheckpointSource = self._source(settings, model_downloader)
        target: TritonRepositoryTarget = TritonRepositoryTarget(
            TritonModelRepository(directory / DetectorExportManifest.TRITON_REPOSITORY_DIRECTORY),
            Path(settings.weights).name if model_name_prefix is None else model_name_prefix,
            TritonModelConfig() if config is None else config,
        )
        return self._export(settings, source, directory, target)

    def _source(self, settings: DetectorSettings, model_downloader: ModelDownloader) -> CheckpointSource:
        if settings.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"export from a checkpoint with runtime {RuntimeKind.PYTORCH}. got {settings.runtime}")
        if settings.backend not in self.EXPORTABLE_BACKENDS:
            raise ValueError(
                f"{settings.backend} detectors cannot be exported to ONNX. "
                + f"exportable: {sorted(backend.value for backend in self.EXPORTABLE_BACKENDS)}"
            )
        source: CheckpointSource = CheckpointSource.resolve(settings, model_downloader)
        CheckpointConfig.read(source).validate(settings.backend)
        return source

    def _export(
        self, settings: DetectorSettings, source: CheckpointSource, directory: Path, target: GraphExportTarget
    ) -> DetectorExportManifest:
        graph_destination: GraphDestination = target.destination(self.DETECTOR_ROLE)
        processor: DetectionImageProcessor = source.load_processor()
        model: PreTrainedModel = source.load_model()
        probes: list[torch.Tensor] = [self._pixels(processor, size, 1) for size in self.PROBE_IMAGE_SIZES]
        is_fixed_size: bool = len({tuple(probe.shape) for probe in probes}) == 1
        dynamic_axes: dict[int, str] = (
            {0: self.BATCH_AXIS} if is_fixed_size else {0: self.BATCH_AXIS, 2: self.HEIGHT_AXIS, 3: self.WIDTH_AXIS}
        )
        example: torch.Tensor = self._pixels(processor, self.PROBE_IMAGE_SIZES[0], self.BATCH_SIZE)
        self.exporter.export(
            DetectionGraph(model.float().cpu()).eval(),
            {DetectionGraph.INPUT_NAMES[0]: example},
            DetectionGraph.OUTPUT_NAMES,
            {DetectionGraph.INPUT_NAMES[0]: dynamic_axes},
            graph_destination.path,
        )
        model.config.save_pretrained(directory)
        processor.save_pretrained(directory)
        manifest: DetectorExportManifest = DetectorExportManifest(
            backend=settings.backend,
            source_weights=settings.weights,
            runtime=target.runtime,
            detector=graph_destination.name,
        )
        manifest.write(directory)
        return manifest

    @staticmethod
    def _pixels(processor: DetectionImageProcessor, size: tuple[int, int], count: int) -> torch.Tensor:
        return processor(images=[Image.new("RGB", size) for _ in range(count)], return_tensors="pt", device=None)[
            "pixel_values"
        ]
