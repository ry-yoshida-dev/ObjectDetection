from typing import override

import torch

from .convolution import Convolution
from .depthwise_convolution import DepthwiseConvolution


class Bottleneck(torch.nn.Module):
    """
    1x1 and 3x3 convolution, added to their input where ``is_residual``.
    """

    def __init__(self, channels: int, *, is_residual: bool, is_depthwise: bool) -> None:
        """
        Parameters
        ----------
        channels : int
            Channels of input and output.
        is_residual : bool
            Whether the input is added to the output.
        is_depthwise : bool
            Whether the 3x3 convolution is split.
        """
        super().__init__()
        self.conv1: Convolution = Convolution(channels, channels, 1)
        self.conv2: Convolution | DepthwiseConvolution = DepthwiseConvolution.spatial(
            channels, channels, is_depthwise=is_depthwise
        )
        self.is_residual: bool = is_residual

    @override
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Transform features of shape (B, C, H, W).
        """
        convolved: torch.Tensor = self.conv2(self.conv1(features))
        return convolved + features if self.is_residual else convolved
