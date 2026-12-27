from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .detr.detector import DetrDetector
    from .onnx_file.rtmdet.detector import RtmdetDetector
    from .onnx_file.yolox.detector import YoloxDetector
    from .ultralytics.detector import UltralyticsDetector


class DetectorBackend(StrEnum):
    """
    Implementations ``DetectorSettings`` chooses from, each with a folder of its own under ``backends``.

    Models that run through the same code and differ only by checkpoint share one backend.

    Attributes
    ----------
    DETR : str
        DETR and its successors in Hugging Face ``transformers`` (RT-DETR, D-FINE, RF-DETR, YOLOS and others);
        the parameter ``family`` names which.
    RTMDET : str
        RTMDet, as ONNX files exported by OpenMMLab's mmdeploy.
    ULTRALYTICS : str
        YOLO26, YOLO11 and the other detection models of the Ultralytics library, which the extra ``ultralytics``
        installs; library and weights are under AGPL-3.0.
    YOLOX : str
        YOLOX, as the ONNX files its authors publish.
    """

    DETR = "detr"
    RTMDET = "rtmdet"
    ULTRALYTICS = "ultralytics"
    YOLOX = "yolox"

    @property
    def detector_class(
        self,
    ) -> type[DetrDetector] | type[RtmdetDetector] | type[UltralyticsDetector] | type[YoloxDetector]:
        """
        Detector of the backend, importing this backend only.

        Returns
        -------
        type[DetrDetector] | type[RtmdetDetector] | type[UltralyticsDetector] | type[YoloxDetector]
            The class in the folder of the backend, whose ``load`` takes the settings and a downloader.
        """
        match self:
            case DetectorBackend.DETR:
                from .detr.detector import DetrDetector

                return DetrDetector
            case DetectorBackend.RTMDET:
                from .onnx_file.rtmdet.detector import RtmdetDetector

                return RtmdetDetector
            case DetectorBackend.ULTRALYTICS:
                from .ultralytics.detector import UltralyticsDetector

                return UltralyticsDetector
            case DetectorBackend.YOLOX:
                from .onnx_file.yolox.detector import YoloxDetector

                return YoloxDetector
