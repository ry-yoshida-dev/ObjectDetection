from typing import override

import torch

from .convolution import Convolution


class DepthwiseConvolution(torch.nn.Module):
    """
    3x3 convolution of each channel by itself, then a 1x1 convolution across them.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        """
        Parameters
        ----------
        in_channels : int
            Channels of the input.
        out_channels : int
            Channels of the output.
        stride : int
            Stride of the 3x3 convolution.
        """
        super().__init__()
        self.dconv: Convolution = Convolution(in_channels, in_channels, 3, stride, groups=in_channels)
        self.pconv: Convolution = Convolution(in_channels, out_channels, 1)

    @classmethod
    def spatial(
        cls, in_channels: int, out_channels: int, stride: int = 1, *, is_depthwise: bool
    ) -> "Convolution | DepthwiseConvolution":
        """
        Create the 3x3 convolution of an architecture.

        Parameters
        ----------
        in_channels : int
            Channels of the input.
        out_channels : int
            Channels of the output.
        stride : int
            Stride.
        is_depthwise : bool
            Whether the architecture splits its 3x3 convolutions.

        Returns
        -------
        Convolution | DepthwiseConvolution
            The layer.
        """
        return (
            cls(in_channels, out_channels, stride)
            if is_depthwise
            else Convolution(in_channels, out_channels, 3, stride)
        )

    @override
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Convolve features of shape (B, C, H, W).
        """
        convolved: torch.Tensor = self.pconv(self.dconv(features))
        return convolved
