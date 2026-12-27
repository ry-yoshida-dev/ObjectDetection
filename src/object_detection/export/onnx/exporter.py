from pathlib import Path

from inference_engine import ExportManifest, OnnxCheckpointSource, OnnxExportSettings
from model_downloader import ModelDownloader

from ...settings import DetectorSettings


class DetectorExporter:
    """
    Exports the checkpoint of any backend that has one to ONNX, for ONNX Runtime or a Triton server.

    The settings then name the export directory as ``weights``, with ``runtime`` ``ONNX`` or ``TRITON``. What is
    exported comes from ``DetectorParameters.onnx_source`` of the backend.
    """

    def export(
        self,
        settings: DetectorSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportManifest:
        """
        Export the checkpoint of ``settings``.

        Parameters
        ----------
        settings : DetectorSettings
            Backend and weights; ``device`` and ``precision`` are ignored, exported models are float32.
        directory : Path
            Directory to write; created when missing. A Triton model repository goes into its
            ``ExportManifest.TRITON_REPOSITORY_DIRECTORY``.
        export_settings : OnnxExportSettings | None
            Runtime to export for, with the names and serving options of Triton models; None exports for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportManifest
            Manifest of the backend, saved in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If ``settings.runtime`` is not ``PYTORCH``, the backend or its model cannot be exported, the checkpoint
            contradicts the settings, or the Triton model name is not a valid directory name.
        """
        settings.check_exportable()
        source: OnnxCheckpointSource[ExportManifest] = settings.backend_parameters.onnx_source(
            settings, ModelDownloader() if model_downloader is None else model_downloader
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        return targets.exporter(directory, settings.weights).export_checkpoint(source)
