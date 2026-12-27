from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from model_downloader import ModelDownloader

from ..parameters import DetectorParameters
from .family import DetrFamily

if TYPE_CHECKING:
    from ...settings import DetectorSettings
    from .detector import DetrDetector
    from .export.onnx import DetrOnnxSource


@dataclass(frozen=True, kw_only=True)
class DetrParameters(DetectorParameters):
    """
    Parameters of DETR-style detectors: the ``parameters`` section of ``DetectorSettings`` with ``backend: detr``.

    Everything else that differs between checkpoints, such as the input size and the labels of the output columns, is
    read from the checkpoint. ``weights`` of the settings is the name or repository id of catalog weights, a local
    checkpoint directory or another Hub repository; with ``runtime`` ``onnx`` or ``triton``, it is a directory
    ``DetectorExporter`` wrote.

    Attributes
    ----------
    family : DetrFamily
        Model family the checkpoint must belong to.
    revision : str | None
        Branch, tag or commit hash of a Hub repository the catalog does not declare; None for ``main``. Catalog weights
        are pinned, so it must be None for them; local directories ignore it.

    Raises
    ------
    ValueError
        If ``revision`` is blank.
    """

    family: DetrFamily
    revision: str | None = None

    def __post_init__(self) -> None:
        if self.revision is not None and not self.revision.strip():
            raise ValueError("revision must not be blank; use None for main.")

    @override
    def check(self, settings: DetectorSettings) -> None:
        """
        Reject a revision given for catalog weights, which are pinned.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters.

        Raises
        ------
        ValueError
            If ``revision`` is given for catalog weights.
        """
        if self.revision is not None and settings.is_catalog_weights:
            raise ValueError(f"{settings.weights} is catalog weights, pinned to a revision; revision is for others.")

    @override
    def build_detector(self, settings: DetectorSettings, model_downloader: ModelDownloader) -> DetrDetector:
        """
        Load the checkpoint, or the export directory, ``settings.weights`` names.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        DetrDetector
            Loaded detector.
        """
        from .detector import DetrDetector

        return DetrDetector.load(settings, self, model_downloader)

    @override
    def onnx_source(self, settings: DetectorSettings, model_downloader: ModelDownloader) -> DetrOnnxSource:
        """
        Load the checkpoint ``settings.weights`` names, for export.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        DetrOnnxSource
            Loaded checkpoint.
        """
        from .export.onnx import DetrOnnxSource

        return DetrOnnxSource.load(settings, self, model_downloader)
