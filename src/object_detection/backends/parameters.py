from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from model_downloader import ModelDownloader

if TYPE_CHECKING:
    from inference_engine import ExportManifest, OnnxCheckpointSource

    from ..detector import ObjectDetector
    from ..settings import DetectorSettings


class DetectorParameters(ABC):
    """
    What only one backend needs, the ``parameters`` section of ``DetectorSettings``, which also loads the
    detector of the backend and says how it is exported.

    Each backend's dataclass holds only its own fields; what every backend has stays in the settings.
    """

    @abstractmethod
    def check(self, settings: DetectorSettings) -> None:
        """
        Reject settings the backend cannot run, when they are built and before anything is loaded.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters, whose own fields are already checked.

        Raises
        ------
        ValueError
            If the backend does not run with the ``runtime``, or ``weights`` and these parameters contradict.
        """

    @abstractmethod
    def build_detector(self, settings: DetectorSettings, model_downloader: ModelDownloader) -> ObjectDetector:
        """
        Load the detector, checking the intended use of the weights before anything is downloaded.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        ObjectDetector
            Loaded detector.
        """

    def onnx_source(
        self, settings: DetectorSettings, model_downloader: ModelDownloader
    ) -> OnnxCheckpointSource[ExportManifest]:
        """
        Load the checkpoint for ``DetectorExporter``; refused unless the backend has checkpoints to export.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        OnnxCheckpointSource[ExportManifest]
            Loaded checkpoint, with everything the export needs of it.

        Raises
        ------
        ValueError
            If the backend or its model cannot be exported.
        """
        raise ValueError(f"backend {settings.backend} cannot be exported to ONNX.")
