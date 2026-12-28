from collections.abc import Sequence
from dataclasses import dataclass

import torch
from geometry import Box2DFormat, Boxes2D
from image_tools import ImagePlacement, ImageResizer, ImageSize
from inference_engine import HostUploader


@dataclass(frozen=True, kw_only=True)
class BoxRestorer:
    """
    Maps the boxes a network finds in resized images back to the images.

    Attributes
    ----------
    resizer : ImageResizer
        What resized the images.
    """

    resizer: ImageResizer

    def restore(self, boxes: Boxes2D[torch.Tensor], image_sizes: Sequence[ImageSize]) -> Boxes2D[torch.Tensor]:
        """
        Map boxes back without making the host wait for the device.

        Parameters
        ----------
        boxes : Boxes2D[torch.Tensor]
            Boxes in the pixels of the resized images, shape (B, N, 4).
        image_sizes : Sequence[ImageSize]
            Size of each image before it was resized.

        Returns
        -------
        Boxes2D[torch.Tensor]
            XYXY boxes in the pixels of each image, float32, shape (B, N, 4); parts outside the image are not cut off.
        """
        places: list[ImagePlacement] = [self.resizer.placement(size) for size in image_sizes]
        rows: list[list[float]] = [[place.left, place.top] * 2 + [place.scale_x, place.scale_y] * 2 for place in places]
        # One upload for the borders and the scales.
        placements: torch.Tensor = HostUploader.tensor(rows, torch.float32, boxes.value.device).unsqueeze(1)
        borders, scales = placements.chunk(2, dim=2)
        return Boxes2D((boxes.to_format(Box2DFormat.XYXY).float() - borders) / scales, Box2DFormat.XYXY)
