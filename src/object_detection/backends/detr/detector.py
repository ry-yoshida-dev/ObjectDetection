from collections.abc import Sequence
from pathlib import Path
from typing import override

import torch
from array_type import Int64Array
from image_size import ImageSize
from inference_engine import GraphRuntime, RuntimeKind, TorchGraphRuntime, TorchRuntime
from license_kit import UseAssessment
from model_downloader import ModelDownloader
from PIL import Image
from transformers.image_processing_utils import BaseImageProcessor

from ...detector import ObjectDetector
from ...labels import LabelSet
from ...post_processing import PostProcessing
from ...result.tensors import DetectionTensors
from ...settings import DetectorSettings
from ...weights import DETECTION_WEIGHTS
from .checkpoint import DetrCheckpointConfig, DetrCheckpointSource, DetrLabelColumns
from .class_scoring import DetrClassScoring
from .export import DetrExportManifest
from .graph import DetrGraph
from .parameters import DetrParameters
from .pixel_batch import DetrPixelBatch
from .query_decoder import DetrQueryDecoder
from .tensor_name import DetrTensorName


class DetrDetector(ObjectDetector):
    """
    Detector of the ``detr`` backend: runs a checkpoint of any ``DetrFamily``, or its export, on any graph runtime.

    The checkpoint's image processor prepares each image, on the device the PyTorch graph runs on (else where the
    images are), a ``GraphRuntime`` (PyTorch, ONNX Runtime or Triton) scores every query through ``run_tensors``, so
    its outputs stay on the device the runtime leaves them on, and a ``DetrQueryDecoder`` maps the scores onto the label
    set on that device. The families share this path: they differ only in processor settings, read from the
    checkpoint, and in ``DetrClassScoring``.
    """

    def __init__(
        self,
        settings: DetectorSettings,
        processor: BaseImageProcessor,
        graph: GraphRuntime,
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
        graph : GraphRuntime
            Graph from ``pixel_values`` to ``logits`` and ``pred_boxes``, as ``DetrGraph`` defines it.
        label_columns : DetrLabelColumns
            Class of every classifier column.
        scoring : DetrClassScoring
            How the classifier scores classes.
        use_assessment : UseAssessment | None
            Assessment of the intended use the checkpoint was loaded for, or None when no use policy was checked.

        Raises
        ------
        ValueError
            If the graph has other inputs or outputs.
        KeyError
            If ``settings.post_processing`` names a class the label set lacks.
        """
        super().__init__(settings, use_assessment=use_assessment)
        if graph.input_names != DetrGraph.INPUT_NAMES or graph.output_names != DetrGraph.OUTPUT_NAMES:
            raise ValueError(
                f"the graph must map {DetrGraph.INPUT_NAMES} to {DetrGraph.OUTPUT_NAMES}. "
                + f"got {graph.input_names} to {graph.output_names}"
            )
        self._processor: BaseImageProcessor = processor
        self._graph: GraphRuntime = graph
        self._label_columns: DetrLabelColumns = label_columns
        self._decoder: DetrQueryDecoder = DetrQueryDecoder(scoring, label_columns)
        self._preprocessing_device: torch.device | None = (
            graph.runtime.device if isinstance(graph, TorchGraphRuntime) else None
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
            Weights, runtime, label set, post-processing and batching.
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
            not match ``dataset_label_set``, or ``weights_license`` is given for an export of a catalog checkpoint.
        OSError
            If the checkpoint cannot be found or has no safetensors weights.
        """
        manifest: DetrExportManifest | None = None
        if settings.runtime is not RuntimeKind.PYTORCH:
            manifest = cls._read_manifest(settings, parameters)
        source: DetrCheckpointSource
        if manifest is None:
            source = DetrCheckpointSource.resolve(settings, parameters, model_downloader)
        else:
            source = DetrCheckpointSource(
                keywords=model_downloader.hub_settings.pretrained_keywords(settings.weights),
                use_assessment=model_downloader.assess(
                    DETECTION_WEIGHTS, manifest.source_weights, licensing=settings.weights_license
                ),
            )
        checkpoint: DetrCheckpointConfig = DetrCheckpointConfig.read(source)
        checkpoint.validate(parameters.family)
        scoring: DetrClassScoring = checkpoint.class_scoring()
        label_columns: DetrLabelColumns = checkpoint.label_columns(settings.dataset_label_set)
        processor: BaseImageProcessor = source.load_processor()
        graph: GraphRuntime
        if manifest is None:
            graph = TorchGraphRuntime(
                DetrGraph(source.load_model()),
                TorchRuntime(settings.device, settings.precision),
                DetrGraph.INPUT_NAMES,
                DetrGraph.OUTPUT_NAMES,
            )
        else:
            graph = settings.open_graph(Path(settings.weights), manifest.detector)
        return cls(settings, processor, graph, label_columns, scoring, use_assessment=source.use_assessment)

    @property
    @override
    def label_set(self) -> LabelSet:
        """
        Label set the classes of every detection belong to.

        Returns
        -------
        LabelSet
            The label set of ``label_columns``.
        """
        return self._label_columns.label_set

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
        if manifest.runtime is not settings.runtime:
            raise ValueError(
                f"{settings.weights} was exported for runtime {manifest.runtime}, not {settings.runtime}; "
                + "export the checkpoint again for this runtime."
            )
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
            outputs: dict[str, torch.Tensor] = self._graph.run_tensors(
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
