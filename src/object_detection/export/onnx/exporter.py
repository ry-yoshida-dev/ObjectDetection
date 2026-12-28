from pathlib import Path

from inference_engine import ExportedModels, OnnxExportSettings
from model_downloader import ModelDownloader

from ...backends import DetectorBackend
from ...backends.detr.export.onnx import DetrOnnxSource
from ...settings.detector import DetectorSettings


class DetectorExporter:
    """
    Exports a checkpoint to ONNX, for ONNX Runtime or a Triton server. Only checkpoints of
    the ``detr`` backend can be exported.

    The settings then name the export directory as ``weights.name``, with ``runtime`` ``ONNX`` or ``TRITON``.
    """

    def export(
        self,
        settings: DetectorSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedModels:
        """
        Export the checkpoint of ``settings``.

        Parameters
        ----------
        settings : DetectorSettings
            Backend and weights; ``device`` and ``precision`` are ignored, exported models are float32.
        directory : Path
            Directory to write; created when missing. A Triton model repository goes into its
            ``ExportedModels.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedModels
            Exported models of the backend, as recorded in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If ``settings.execution.runtime`` is not ``PYTORCH``, the backend or its model cannot be exported, the
            checkpoint contradicts the settings, or the Triton model name is not a valid directory name.
        """
        settings.execution.check_exportable()
        if settings.backend is not DetectorBackend.DETR:
            raise ValueError(f"backend {settings.backend} cannot be exported to ONNX.")
        source: DetrOnnxSource = DetrOnnxSource.load(
            settings, ModelDownloader() if model_downloader is None else model_downloader
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        return targets.exporter(directory, settings.weights.name).export_checkpoint(source)
