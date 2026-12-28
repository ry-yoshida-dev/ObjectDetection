from dataclasses import dataclass
from typing import ClassVar

import torch
from image_tools import ImageSize


@dataclass(frozen=True)
class YoloxGrid:
    """
    The grid cells YOLOX predicts one box at, for ``YoloxDetector``: every cell of three grids over the input, one per
    stride.

    Attributes
    ----------
    input_size : ImageSize
        Size of the input, whose sides are multiples of the largest stride.
    """

    STRIDES: ClassVar[tuple[int, ...]] = (8, 16, 32)

    input_size: ImageSize

    @property
    def cell_count(self) -> int:
        """
        Number of cells of all grids.

        Returns
        -------
        int
            Boxes the model predicts per image.
        """
        return sum((self.input_size.width // s) * (self.input_size.height // s) for s in self.STRIDES)

    def decode(self, predictions: torch.Tensor) -> torch.Tensor:
        """
        Turn what the model predicts relative to each cell into boxes.

        Parameters
        ----------
        predictions : torch.Tensor
            Offset of the center from the cell and logarithm of the size, all in strides, shape (B, N, 4), the cells of
            the smallest stride first and each grid row by row.

        Returns
        -------
        torch.Tensor
            Boxes as (cx, cy, w, h) in input pixels, shape (B, N, 4).
        """
        device: torch.device = predictions.device
        corners: list[torch.Tensor] = []
        strides: list[torch.Tensor] = []
        for stride in self.STRIDES:
            rows, columns = torch.meshgrid(
                torch.arange(self.input_size.height // stride, dtype=torch.float32, device=device),
                torch.arange(self.input_size.width // stride, dtype=torch.float32, device=device),
                indexing="ij",
            )
            corners.append(torch.stack((columns, rows), dim=2).reshape(-1, 2))
            strides.append(torch.full((rows.numel(), 1), float(stride), device=device))
        cell_corners: torch.Tensor = torch.cat(corners)
        cell_strides: torch.Tensor = torch.cat(strides)
        return torch.cat(
            ((predictions[..., :2] + cell_corners) * cell_strides, predictions[..., 2:].exp() * cell_strides), dim=2
        )
