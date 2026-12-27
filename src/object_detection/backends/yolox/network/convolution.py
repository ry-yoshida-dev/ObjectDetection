from typing import override

import torch


class Convolution(torch.nn.Module):
    """
    Convolution without bias that keeps the size at stride 1, batch normalization and SiLU.
    """

    # The authors train with this epsilon instead of PyTorch's, and checkpoints do not record it.
    BATCH_NORM_EPSILON: float = 1e-3

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, groups: int = 1) -> None:
        """
        Parameters
        ----------
        in_channels : int
            Channels of the input.
        out_channels : int
            Channels of the output.
        kernel_size : int
            Odd side of the kernel.
        stride : int
            Stride.
        groups : int
            Groups of channels convolved separately.
        """
        super().__init__()
        self.conv: torch.nn.Conv2d = torch.nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding=kernel_size // 2, groups=groups, bias=False
        )
        self.bn: torch.nn.BatchNorm2d = torch.nn.BatchNorm2d(out_channels, eps=self.BATCH_NORM_EPSILON)

    @override
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Convolve features of shape (B, C, H, W).
        """
        normalized: torch.Tensor = self.bn(self.conv(features))
        return torch.nn.functional.silu(normalized)
