from pathlib import Path

from license_kit import UseAssessment

from ..backends.detr import CheckpointConfig, CheckpointSource, ClassScoring, DetectionImageProcessor, DetrDetector
from ..labels import CheckpointLabelMap
from ..settings import DetectorSettings
from .manifest import DetectorExportManifest


class DetectorExportLoader:
    """
    Creates the detector of an export directory, its graph run by ONNX Runtime or by a Triton server.
    """

    @staticmethod
    def load(settings: DetectorSettings, use_assessment: UseAssessment | None = None) -> DetrDetector:
        """
        Load the detector of an export directory.

        Parameters
        ----------
        settings : DetectorSettings
            Export directory as ``weights_path``, with the backend and ``runtime`` it was exported for; with ``ONNX``,
            ``onnx_providers`` or else the providers of ``device`` run the graph, and with ``TRITON``, the server at
            ``triton_url`` does, over ``triton_protocol``.
        use_assessment : UseAssessment | None
            Assessment of the intended use, checked by the caller; None when none was checked.

        Returns
        -------
        DetrDetector
            Detector on the exported graph.

        Raises
        ------
        ValueError
            If the export was made for another backend or runtime, or its labels do not match
            ``dataset_label_set``.
        """
        directory: Path = Path(settings.weights_path)
        manifest: DetectorExportManifest = DetectorExportManifest.read(directory)
        if manifest.backend is not settings.backend:
            raise ValueError(f"{directory} was exported from a {manifest.backend} checkpoint, not {settings.backend}.")
        if manifest.runtime is not settings.runtime:
            raise ValueError(
                f"{directory} was exported for runtime {manifest.runtime}, not {settings.runtime}; "
                + "export the checkpoint again for this runtime."
            )
        source: CheckpointSource = CheckpointSource.local(directory)
        checkpoint: CheckpointConfig = CheckpointConfig.read(source)
        checkpoint.validate(settings.backend)
        scoring: ClassScoring = checkpoint.class_scoring(settings.backend)
        label_map: CheckpointLabelMap = checkpoint.label_map(settings.dataset_label_set, manifest.source_weights_path)
        processor: DetectionImageProcessor = source.load_processor()
        return DetrDetector(
            settings,
            processor,
            settings.open_graph(directory, manifest.detector),
            label_map,
            scoring,
            use_assessment=use_assessment,
        )
