from enum import Enum

import numpy as np
from array_type import Float64Array

from ..result import ImageSize


class ReferenceLength(Enum):
    """
    Length that drawing sizes are proportional to, so drawings look alike at every image resolution.

    The image-wide references give every box the same line width and font size; the per-box references scale each
    box's line and label with the box, which suits close-ups with few, large objects.

    Attributes
    ----------
    IMAGE_DIAGONAL : str
        Diagonal of the image; independent of orientation and aspect ratio.
    IMAGE_SHORT_SIDE : str
        Shorter side of the image.
    IMAGE_LONG_SIDE : str
        Longer side of the image.
    BOX_DIAGONAL : str
        Diagonal of each box.
    BOX_SHORT_SIDE : str
        Shorter side of each box.
    """

    IMAGE_DIAGONAL = "image_diagonal"
    IMAGE_SHORT_SIDE = "image_short_side"
    IMAGE_LONG_SIDE = "image_long_side"
    BOX_DIAGONAL = "box_diagonal"
    BOX_SHORT_SIDE = "box_short_side"

    @property
    def is_per_box(self) -> bool:
        """
        Whether the length differs from box to box.

        Returns
        -------
        bool
            True for the box references.
        """
        match self:
            case ReferenceLength.BOX_DIAGONAL | ReferenceLength.BOX_SHORT_SIDE:
                return True
            case ReferenceLength.IMAGE_DIAGONAL | ReferenceLength.IMAGE_SHORT_SIDE | ReferenceLength.IMAGE_LONG_SIDE:
                return False

    def lengths(self, image_size: ImageSize, box_widths: Float64Array, box_heights: Float64Array) -> Float64Array:
        """
        Compute the reference length of each box in pixels.

        Parameters
        ----------
        image_size : ImageSize
            Size of the image the boxes are drawn on.
        box_widths : Float64Array
            Width of each box in pixels, shape (N,).
        box_heights : Float64Array
            Height of each box in pixels, shape (N,).

        Returns
        -------
        Float64Array
            Length per box, shape (N,).
        """
        width: float = float(image_size.width)
        height: float = float(image_size.height)
        match self:
            case ReferenceLength.IMAGE_DIAGONAL:
                return np.full(len(box_widths), np.hypot(width, height), dtype=np.float64)
            case ReferenceLength.IMAGE_SHORT_SIDE:
                return np.full(len(box_widths), min(width, height), dtype=np.float64)
            case ReferenceLength.IMAGE_LONG_SIDE:
                return np.full(len(box_widths), max(width, height), dtype=np.float64)
            case ReferenceLength.BOX_DIAGONAL:
                return np.hypot(box_widths, box_heights).astype(np.float64)
            case ReferenceLength.BOX_SHORT_SIDE:
                return np.minimum(box_widths, box_heights).astype(np.float64)
