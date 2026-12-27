from typing import ClassVar, override

import torch

from .convolution import Convolution


class SpatialPyramidPooling(torch.nn.Module):
    """
    Joins features with their maxima over windows of several sizes.
    """

    WINDOWS: ClassVar[tuple[int, ...]] = (5, 9, 13)

    def __init__(self, channels: int) -> None:
        """
        Parameters
        ----------
        channels : int
            Channels of input and output.
        """
        super().__init__()
        self.conv1: Convolution = Convolution(channels, channels // 2, 1)
        self.conv2: Convolution = Convolution(channels // 2 * (len(self.WINDOWS) + 1), channels, 1)

    @override
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Pool features of shape (B, C, H, W), keeping their size.
        """
        reduced: torch.Tensor = self.conv1(features)
        pooled: list[torch.Tensor] = [
            torch.nn.functional.max_pool2d(reduced, window, stride=1, padding=window // 2) for window in self.WINDOWS
        ]
        joined: torch.Tensor = self.conv2(torch.cat((reduced, *pooled), 1))
        return joined
