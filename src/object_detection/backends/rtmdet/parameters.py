from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from model_downloader import ModelDownloader

from ...runtimes.onnx import OnnxParameters

if TYPE_CHECKING:
    from ...settings import DetectorSettings
    from .detector import RtmdetDetector


@dataclass(frozen=True, kw_only=True)
class RtmdetParameters(OnnxParameters):
    """
    Parameters of RTMDet: the ``parameters`` section of ``DetectorSettings`` with ``backend: rtmdet``.

    The model is one mmdeploy exported, ``end2end.onnx``, which removes overlapping boxes itself. Its thresholds were
    fixed at the export and cannot be changed here: in the packaged weights, boxes overlapping a better one with an IoU
    above 0.5 and boxes scoring below 0.05 are gone, and at most 100 remain (``detail.json`` of the archives). A lower
    ``confidence_threshold`` therefore finds nothing more.
    """

    @override
    def build_detector(self, settings: DetectorSettings, model_downloader: ModelDownloader) -> RtmdetDetector:
        """
        Open the model ``settings.weights`` names.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        RtmdetDetector
            Loaded detector.
        """
        from .detector import RtmdetDetector

        return RtmdetDetector.load(settings, self, model_downloader)
