from enum import StrEnum

from ...preprocessing import PixelNormalization

_RAW_BGR: PixelNormalization = PixelNormalization(is_bgr=True)
_IMAGENET_RGB: PixelNormalization = PixelNormalization(
    is_bgr=False,
    mean=(0.485 * 255, 0.456 * 255, 0.406 * 255),
    standard_deviation=(0.229 * 255, 0.224 * 255, 0.225 * 255),
)


class YoloxNormalization(StrEnum):
    """
    Pixel values YOLOX weights were trained on, which the weights do not say. The wrong one raises no error and only
    makes detections worse.

    Attributes
    ----------
    RAW_BGR : str
        BGR values in ``[0, 255]``: the YOLOX repository since version 0.1.1, and all its published ONNX files.
    IMAGENET_RGB : str
        RGB values normalized with the ImageNet statistics: ByteTrack, and YOLOX before 0.1.1, whose tools call it
        ``legacy``.
    """

    RAW_BGR = "raw_bgr"
    IMAGENET_RGB = "imagenet_rgb"

    @property
    def pixels(self) -> PixelNormalization:
        """
        The normalization itself.

        Returns
        -------
        PixelNormalization
            Normalization of RGB values in ``[0, 255]``.
        """
        match self:
            case YoloxNormalization.RAW_BGR:
                return _RAW_BGR
            case YoloxNormalization.IMAGENET_RGB:
                return _IMAGENET_RGB
