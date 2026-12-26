from collections.abc import Sequence
from typing import ClassVar

import torch
from array_type import Int64Array
from hugging_face_account import HubSettings
from inference_engine import GraphRuntime, TorchGraphRuntime, TorchRuntime
from license_kit import UseAssessment
from PIL import Image

from ...detector import ObjectDetector
from ...labels import CheckpointLabelMap, LabelSet
from ...options import DetectorBackend, PostProcessing
from ...result import DetectionResult, ImageSize
from ...settings import DetectorSettings
from ...tensor_result import DetectionTensors
from .checkpoint_config import CheckpointConfig
from .checkpoint_source import CheckpointSource
from .class_scoring import ClassScoring
from .detection_graph import DetectionGraph
from .image_processor import DetectionImageProcessor
from .pixel_batch import PixelBatch
from .query_decoder import QueryDecoder


class DetrDetector(ObjectDetector):
    """
    Detector for every DETR-style checkpoint of ``transformers``, on any graph runtime.

    The checkpoint's image processor prepares each image, on the device the PyTorch graph runs on (else where the
    images are), a ``GraphRuntime`` (PyTorch, ONNX Runtime or Triton) scores every query through ``run_tensors``, so
    its outputs stay on the device the runtime leaves them on, and a ``QueryDecoder`` maps the scores onto the label
    set on that device. Every supported family shares this path: they differ only in processor settings, read from the
    checkpoint, and in ``ClassScoring``.
    """

    BACKENDS: ClassVar[frozenset[DetectorBackend]] = frozenset(DetectorBackend)

    def __init__(
        self,
        settings: DetectorSettings,
        processor: DetectionImageProcessor,
        graph: GraphRuntime,
        label_map: CheckpointLabelMap,
        scoring: ClassScoring,
        *,
        use_assessment: UseAssessment | None = None,
    ) -> None:
        """
        Parameters
        ----------
        settings : DetectorSettings
            Backend, label set, post-processing and batching.
        processor : DetectionImageProcessor
            Image processor of the checkpoint.
        graph : GraphRuntime
            Graph from ``pixel_values`` to ``logits`` and ``pred_boxes``, as ``DetectionGraph`` defines it.
        label_map : CheckpointLabelMap
            Category of every classifier column.
        scoring : ClassScoring
            How the classifier scores classes.
        use_assessment : UseAssessment | None
            Assessment of the intended use the checkpoint was loaded for, or None when no use policy was checked.

        Raises
        ------
        ValueError
            If the settings are for another backend or the graph has other inputs or outputs.
        KeyError
            If ``settings.post_processing`` names a class the label set lacks.
        """
        super().__init__(settings, use_assessment=use_assessment)
        if graph.input_names != DetectionGraph.INPUT_NAMES or graph.output_names != DetectionGraph.OUTPUT_NAMES:
            raise ValueError(
                f"the graph must map {DetectionGraph.INPUT_NAMES} to {DetectionGraph.OUTPUT_NAMES}. "
                + f"got {graph.input_names} to {graph.output_names}"
            )
        self._processor: DetectionImageProcessor = processor
        self._graph: GraphRuntime = graph
        self._label_map: CheckpointLabelMap = label_map
        self._decoder: QueryDecoder = QueryDecoder(scoring, label_map)
        self._preprocessing_device: torch.device | None = (
            graph.runtime.device if isinstance(graph, TorchGraphRuntime) else None
        )
        self.class_indices_of(settings.post_processing)

    @classmethod
    def from_checkpoint(
        cls,
        settings: DetectorSettings,
        hub_settings: HubSettings,
        use_assessment: UseAssessment | None = None,
    ) -> "DetrDetector":
        """
        Load a checkpoint to run with PyTorch.

        The configuration is checked before the weights are loaded, and only safetensors weights are loaded.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``runtime`` ``PYTORCH``.
        hub_settings : HubSettings
            Token, cache directory and offline mode of every download.
        use_assessment : UseAssessment | None
            Assessment of the intended use, checked by the caller before this call; None when none was checked.

        Returns
        -------
        DetrDetector
            Detector on the device and precision of the settings.

        Raises
        ------
        ValueError
            If the checkpoint has another architecture or its labels do not match ``dataset_label_set``.
        OSError
            If the checkpoint cannot be found or has no safetensors weights.
        """
        source: CheckpointSource = CheckpointSource.of(settings.weights_path, settings.revision, hub_settings)
        checkpoint: CheckpointConfig = CheckpointConfig.read(source)
        checkpoint.validate(settings.backend)
        scoring: ClassScoring = checkpoint.class_scoring(settings.backend)
        label_map: CheckpointLabelMap = checkpoint.label_map(settings.dataset_label_set, settings.weights_path)
        processor: DetectionImageProcessor = source.load_processor()
        graph: TorchGraphRuntime = TorchGraphRuntime(
            DetectionGraph(source.load_model()),
            TorchRuntime(settings.device, settings.precision),
            DetectionGraph.INPUT_NAMES,
            DetectionGraph.OUTPUT_NAMES,
        )
        return cls(settings, processor, graph, label_map, scoring, use_assessment=use_assessment)

    @property
    def label_set(self) -> LabelSet:
        """
        Label set the classes of every detection belong to.

        Returns
        -------
        LabelSet
            The label set of the checkpoint's label map.
        """
        return self._label_map.label_set

    @property
    def label_map(self) -> CheckpointLabelMap:
        """
        Category of every classifier column of the checkpoint.

        Returns
        -------
        CheckpointLabelMap
            Mapping found for the checkpoint, with its layout.
        """
        return self._label_map

    def _detect_mini_batch(
        self, images: Sequence[Image.Image], post_processing: PostProcessing, class_indices: Int64Array | None
    ) -> list[DetectionResult]:
        image_sizes: list[ImageSize] = [ImageSize.from_image(image) for image in images]
        return self._detect(images, image_sizes, post_processing, class_indices).to_results()

    def _detect_tensor_mini_batch(
        self, images: Sequence[torch.Tensor], post_processing: PostProcessing, class_indices: Int64Array | None
    ) -> DetectionTensors:
        image_sizes: list[ImageSize] = [ImageSize(width=image.shape[2], height=image.shape[1]) for image in images]
        return self._detect(images, image_sizes, post_processing, class_indices)

    def _detect(
        self,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> DetectionTensors:
        parts: list[DetectionTensors] = []
        order: list[int] = []
        for batch in PixelBatch.group(self._processor, images, self._preprocessing_device):
            outputs: dict[str, torch.Tensor] = self._graph.run_tensors({"pixel_values": batch.pixel_values})
            parts.append(
                self._decoder.decode_tensors(
                    outputs["logits"],
                    outputs["pred_boxes"],
                    [image_sizes[index] for index in batch.image_indices],
                    post_processing,
                    class_indices,
                )
            )
            order.extend(batch.image_indices)
        # Batches follow the processed sizes; the position of every input image in the joined rows restores the order.
        positions: list[int] = sorted(range(len(order)), key=order.__getitem__)
        return DetectionTensors.concatenate(parts).select_images(positions)
