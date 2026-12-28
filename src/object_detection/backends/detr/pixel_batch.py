from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from PIL import Image
from transformers.image_processing_utils import BaseImageProcessor

from ..unusable_image_error import UnusableImageError
from .module import DetrModule


@dataclass(frozen=True, eq=False)
class DetrPixelBatch:
    """
    Images the checkpoint's processor resized to one size, which ``DetrDetector`` runs in one forward pass.

    Images are grouped by size, so none is padded to another's size: padding would shift what boxes are relative to in
    models without a pixel mask (YOLOS) and change results with the batch.
    Checkpoints resizing to a fixed square (RT-DETR, D-FINE, RF-DETR, LW-DETR) put every image in one batch.

    Attributes
    ----------
    image_indices : tuple[int, ...]
        Positions of the images in the mini-batch.
    pixel_values : torch.Tensor
        Processed images, shape (len(image_indices), 3, H, W).

    Raises
    ------
    ValueError
        If there is no image or ``pixel_values`` does not hold one image per index.
    """

    image_indices: tuple[int, ...]
    pixel_values: torch.Tensor

    def __post_init__(self) -> None:
        if not self.image_indices:
            raise ValueError("a pixel batch needs at least one image.")
        if self.pixel_values.ndim != 4 or self.pixel_values.shape[0] != len(self.image_indices):
            shape: tuple[int, ...] = tuple(self.pixel_values.shape)
            raise ValueError(f"pixel_values must have shape ({len(self.image_indices)}, C, H, W). got {shape}")

    @classmethod
    def group(
        cls,
        processor: BaseImageProcessor,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        device: torch.device,
    ) -> list["DetrPixelBatch"]:
        """
        Process images and group them by processed size.

        Images of one input size are processed in one call, since equal inputs give equal outputs without padding;
        groups whose processed sizes agree, as for checkpoints resizing to a fixed square, are joined.

        Parameters
        ----------
        processor : BaseImageProcessor
            Image processor of the checkpoint.
        images : Sequence[Image.Image] | Sequence[torch.Tensor]
            RGB PIL images, or ``uint8`` tensors of shape (3, H, W).
        device : torch.device
            Device to process on, the one of the model.

        Returns
        -------
        list[DetrPixelBatch]
            One batch per processed size, in order of first appearance.

        Raises
        ------
        UnusableImageError
            If the processor cannot resize an image, naming its size: one so elongated that its shorter side would have
            no pixels left.
        """
        by_input_size: defaultdict[tuple[int, ...], list[int]] = defaultdict(list)
        items: list[Image.Image | torch.Tensor] = list(images)
        for index, image in enumerate(items):
            by_input_size[cls._input_size(image)].append(index)
        by_output_size: defaultdict[tuple[int, ...], list[tuple[list[int], torch.Tensor]]] = defaultdict(list)
        for indices in by_input_size.values():
            pixel_values: torch.Tensor = cls._process(processor, items, indices, device)
            by_output_size[tuple(pixel_values.shape[1:])].append((indices, pixel_values))
        return [
            cls(
                image_indices=tuple(index for indices, _ in parts for index in indices),
                pixel_values=parts[0][1] if len(parts) == 1 else torch.cat([values for _, values in parts]),
            )
            for parts in by_output_size.values()
        ]

    @staticmethod
    def _input_size(image: Image.Image | torch.Tensor) -> tuple[int, ...]:
        return image.size if isinstance(image, Image.Image) else tuple(image.shape)

    @staticmethod
    def _process(
        processor: BaseImageProcessor,
        items: list[Image.Image | torch.Tensor],
        indices: list[int],
        device: torch.device,
    ) -> torch.Tensor:
        images: list[Image.Image | torch.Tensor] = [items[index] for index in indices]
        pil_images: list[Image.Image] = [image for image in images if isinstance(image, Image.Image)]
        tensors: list[torch.Tensor] = [image for image in images if isinstance(image, torch.Tensor)]
        if pil_images and tensors:
            raise TypeError("images must be all PIL images or all tensors.")
        batch: list[Image.Image] | list[torch.Tensor] = pil_images if pil_images else tensors
        try:
            pixel_values: torch.Tensor = processor(images=batch, return_tensors="pt", device=device)[
                DetrModule.PIXEL_VALUES
            ]
        except ValueError as error:
            first: Image.Image | torch.Tensor = images[0]
            height, width = (first.height, first.width) if isinstance(first, Image.Image) else first.shape[-2:]
            raise UnusableImageError(
                f"the image processor cannot prepare an image of width {width} and height {height}, which may be too "
                + f"elongated for it: {error}",
                tuple(indices),
            ) from error
        return pixel_values
