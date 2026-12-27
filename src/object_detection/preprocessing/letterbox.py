from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from geometry import Box2DFormat, Boxes2D
from image_size import ImageSize
from inference_engine import HostUpload
from PIL import Image


@dataclass(frozen=True, kw_only=True)
class Letterbox:
    """
    How one image lies in the input of a model: resized, in the top left corner, with a gray border on the right and
    below.

    The backends round the resized size and map boxes back in their own ways, as the code their models were trained
    with does, so each computes the fields itself.

    Attributes
    ----------
    width : int
        Width of the resized image in pixels.
    height : int
        Height of the resized image in pixels.
    scale_x : float
        Input pixels per image pixel along x, which boxes are divided by.
    scale_y : float
        Input pixels per image pixel along y.
    """

    BORDER_VALUE: ClassVar[float] = 114.0

    width: int
    height: int
    scale_x: float
    scale_y: float

    @staticmethod
    def largest_scale(image_size: ImageSize, input_size: ImageSize) -> float:
        """
        Largest scale at which an image fits into the input with its aspect ratio kept.

        Parameters
        ----------
        image_size : ImageSize
            Size of the image.
        input_size : ImageSize
            Size of the input.

        Returns
        -------
        float
            Input pixels per image pixel; above 1 for images smaller than the input.
        """
        return min(input_size.width / image_size.width, input_size.height / image_size.height)

    @staticmethod
    def stack(
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        letterboxes: Sequence["Letterbox"],
        input_size: ImageSize,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Draw every image into its input.

        Images are resized bilinearly without antialiasing and rounded to whole pixel values, as
        ``cv2.resize(..., interpolation=cv2.INTER_LINEAR)`` does for ``uint8`` images, up to one value per pixel.

        Parameters
        ----------
        images : Sequence[Image.Image] | Sequence[torch.Tensor]
            RGB PIL images, or RGB ``uint8`` tensors of shape (3, H, W).
        letterboxes : Sequence[Letterbox]
            Where each image goes.
        input_size : ImageSize
            Size of the input.
        device : torch.device
            Device to resize on, which images elsewhere are copied to first.

        Returns
        -------
        torch.Tensor
            RGB values in ``[0, 255]``, float32, shape (B, 3, input height, input width), on ``device``.
        """
        inputs: torch.Tensor = torch.full(
            (len(images), 3, input_size.height, input_size.width),
            Letterbox.BORDER_VALUE,
            dtype=torch.float32,
            device=device,
        )
        items: list[Image.Image | torch.Tensor] = list(images)
        for row, (image, letterbox) in enumerate(zip(items, letterboxes, strict=True)):
            pixels: torch.Tensor = (
                torch.from_numpy(np.array(image)).permute(2, 0, 1) if isinstance(image, Image.Image) else image
            )
            resized: torch.Tensor = torch.nn.functional.interpolate(
                HostUpload.move(pixels, device).float().unsqueeze(0),
                size=(letterbox.height, letterbox.width),
                mode="bilinear",
                align_corners=False,
            )
            inputs[row, :, : letterbox.height, : letterbox.width] = torch.floor(resized[0] + 0.5)
        return inputs

    @staticmethod
    def restore(boxes: Boxes2D[torch.Tensor], letterboxes: Sequence["Letterbox"]) -> Boxes2D[torch.Tensor]:
        """
        Map boxes from the input back to the images, the inverse of ``stack``.

        Parameters
        ----------
        boxes : Boxes2D[torch.Tensor]
            Boxes in input pixels, shape (B, N, 4).
        letterboxes : Sequence[Letterbox]
            Where each image lies in its input.

        Returns
        -------
        Boxes2D[torch.Tensor]
            XYXY boxes in the pixels of each image, float32, shape (B, N, 4); parts over the border are not cut off.
        """
        scales: torch.Tensor = HostUpload.tensor(
            [[box.scale_x, box.scale_y, box.scale_x, box.scale_y] for box in letterboxes],
            torch.float32,
            boxes.value.device,
        )
        return Boxes2D(boxes.to_format(Box2DFormat.XYXY).float() / scales.unsqueeze(1), Box2DFormat.XYXY)
