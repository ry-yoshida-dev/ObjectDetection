from typing import override

import torch

from .bottleneck import Bottleneck
from .convolution import Convolution


class CrossStagePartial(torch.nn.Module):
    """
    Stage that sends half of its channels through bottlenecks and the other half past them.
    """

    def __init__(
        self, in_channels: int, out_channels: int, block_count: int, *, is_residual: bool, is_depthwise: bool
    ) -> None:
        """
        Parameters
        ----------
        in_channels : int
            Channels of the input.
        out_channels : int
            Channels of the output.
        block_count : int
            Number of bottlenecks.
        is_residual : bool
            Whether the bottlenecks add their input to their output.
        is_depthwise : bool
            Whether 3x3 convolutions are split.
        """
        super().__init__()
        half: int = out_channels // 2
        self.conv1: Convolution = Convolution(in_channels, half, 1)
        self.conv2: Convolution = Convolution(in_channels, half, 1)
        self.conv3: Convolution = Convolution(2 * half, out_channels, 1)
        self.m: torch.nn.Sequential = torch.nn.Sequential(
            *(Bottleneck(half, is_residual=is_residual, is_depthwise=is_depthwise) for _ in range(block_count))
        )

    @override
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Transform features of shape (B, C, H, W).
        """
        joined: torch.Tensor = self.conv3(torch.cat((self.m(self.conv1(features)), self.conv2(features)), 1))
        return joined
