from enum import StrEnum

from .detr import DetrParameters
from .parameters import DetectorParameters
from .rtmdet import RtmdetParameters
from .ultralytics import UltralyticsParameters
from .yolox import YoloxParameters


class DetectorBackend(StrEnum):
    """
    Implementations ``DetectorSettings`` chooses from, one per folder under ``backends``.

    Models that run through the same code and differ only by checkpoint share one backend.

    Attributes
    ----------
    DETR : str
        DETR and its successors in Hugging Face ``transformers`` (RT-DETR, D-FINE, RF-DETR, YOLOS and others);
        ``DetrParameters`` names the family.
    RTMDET : str
        RTMDet, as ONNX graphs exported by OpenMMLab's mmdeploy.
    ULTRALYTICS : str
        YOLO26, YOLO11 and the other detection models of the Ultralytics library, which the extra ``ultralytics``
        installs; library and weights are under AGPL-3.0.
    YOLOX : str
        YOLOX, as the ONNX graphs its authors publish.
    """

    DETR = "detr"
    RTMDET = "rtmdet"
    ULTRALYTICS = "ultralytics"
    YOLOX = "yolox"

    @property
    def parameters_type(self) -> type[DetectorParameters]:
        """
        Parameter dataclass of the backend, which the ``parameters`` section of the settings builds.

        Returns
        -------
        type[DetectorParameters]
            The backend's subclass of ``DetectorParameters``.
        """
        match self:
            case DetectorBackend.DETR:
                return DetrParameters
            case DetectorBackend.RTMDET:
                return RtmdetParameters
            case DetectorBackend.ULTRALYTICS:
                return UltralyticsParameters
            case DetectorBackend.YOLOX:
                return YoloxParameters
