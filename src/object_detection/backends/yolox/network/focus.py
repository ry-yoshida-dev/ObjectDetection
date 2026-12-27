from typing import override

import torch

from .convolution import Convolution


class Focus(torch.nn.Module):
    """
    First layer: every 2x2 block of pixels becomes one position with four times the channels, then a convolution.
    """

    def __init__(self, out_channels: int) -> None:
        """
        Parameters
        ----------
        out_channels : int
            Channels of the output.
        """
        super().__init__()
        self.conv: Convolution = Convolution(3 * 4, out_channels, 3)

    @override
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Turn images of shape (B, 3, H, W) into features of shape (B, C, H / 2, W / 2).
        """
        blocks: torch.Tensor = torch.cat(
            (images[..., ::2, ::2], images[..., 1::2, ::2], images[..., ::2, 1::2], images[..., 1::2, 1::2]), 1
        )
        features: torch.Tensor = self.conv(blocks)
        return features
