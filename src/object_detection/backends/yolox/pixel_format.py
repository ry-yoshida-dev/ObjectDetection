from enum import StrEnum

import torch
from data_scaler import FixedStandardizer

_IMAGENET: FixedStandardizer = FixedStandardizer(
    mean=(0.485 * 255, 0.456 * 255, 0.406 * 255),
    standard_deviation=(0.229 * 255, 0.224 * 255, 0.225 * 255),
)


class YoloxPixelFormat(StrEnum):
    """
    Pixel values YOLOX weights were trained on, which the weights do not say. The wrong one raises no error and only
    makes detections worse.

    Attributes
    ----------
    RAW_BGR : str
        BGR values in ``[0, 255]``: the YOLOX repository since version 0.1.1, and all its published ONNX files.
    IMAGENET_RGB : str
        RGB values standardized with the ImageNet statistics: ByteTrack, and YOLOX before 0.1.1, whose tools call it
        ``legacy``.
    """

    RAW_BGR = "raw_bgr"
    IMAGENET_RGB = "imagenet_rgb"

    def from_rgb(self, images: torch.Tensor) -> torch.Tensor:
        """
        Turn RGB images into what the network takes.

        Parameters
        ----------
        images : torch.Tensor
            Floating-point RGB values in ``[0, 255]``, shape (B, 3, H, W).

        Returns
        -------
        torch.Tensor
            Images in this format, of the same shape, type and device.
        """
        match self:
            case YoloxPixelFormat.RAW_BGR:
                return images.flip(1)
            case YoloxPixelFormat.IMAGENET_RGB:
                return _IMAGENET.transform(images, axis=1)
