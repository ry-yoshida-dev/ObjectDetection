from pathlib import Path

from license_kit import UseAssessment
from model_downloader import ModelDownloader

from ..backends.detr import CheckpointConfig, CheckpointSource, ClassScoring, DetectionImageProcessor, DetrDetector
from ..labels import CheckpointLabelMap
from ..settings import DetectorSettings
from ..weights import DETECTION_WEIGHTS
from .manifest import DetectorExportManifest


class DetectorExportLoader:
    """
    Creates the detector of an export directory, its graph run by ONNX Runtime or by a Triton server.
    """

    @staticmethod
    def load(settings: DetectorSettings, model_downloader: ModelDownloader) -> DetrDetector:
        """
        Load the detector of an export directory, after checking the intended use.

        The use is assessed against the licensing of the checkpoint the graph was exported from, read from the
        manifest: a checkpoint of ``DETECTION_WEIGHTS`` declares its own, any other is assessed against
        ``settings.weights_license``, or as undeclared when it is None.

        Parameters
        ----------
        settings : DetectorSettings
            Export directory as ``weights``, with the backend and ``runtime`` it was exported for; with ``ONNX``,
            the accelerator of ``onnx_runtime`` runs the graph on ``device``, and with ``TRITON``, the server at
            ``triton_url`` does, over ``triton_protocol``.
        model_downloader : ModelDownloader
            Downloader whose use policy is checked and whose Hub settings read the directory.

        Returns
        -------
        DetrDetector
            Detector on the exported graph.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the export was made for another backend or runtime, its labels do not match ``dataset_label_set``,
            or ``weights_license`` is given for a catalog checkpoint.
        """
        directory: Path = Path(settings.weights)
        manifest: DetectorExportManifest = DetectorExportManifest.read(directory)
        if manifest.backend is not settings.backend:
            raise ValueError(f"{directory} was exported from a {manifest.backend} checkpoint, not {settings.backend}.")
        if manifest.runtime is not settings.runtime:
            raise ValueError(
                f"{directory} was exported for runtime {manifest.runtime}, not {settings.runtime}; "
                + "export the checkpoint again for this runtime."
            )
        use_assessment: UseAssessment | None = model_downloader.assess(
            DETECTION_WEIGHTS, manifest.source_weights, licensing=settings.weights_license
        )
        source: CheckpointSource = CheckpointSource(
            keywords=model_downloader.hub_settings.pretrained_keywords(str(directory)), use_assessment=use_assessment
        )
        checkpoint: CheckpointConfig = CheckpointConfig.read(source)
        checkpoint.validate(settings.backend)
        scoring: ClassScoring = checkpoint.class_scoring(settings.backend)
        label_map: CheckpointLabelMap = checkpoint.label_map(settings.dataset_label_set, manifest.source_weights)
        processor: DetectionImageProcessor = source.load_processor()
        return DetrDetector(
            settings,
            processor,
            settings.open_graph(directory, manifest.detector),
            label_map,
            scoring,
            use_assessment=source.use_assessment,
        )
