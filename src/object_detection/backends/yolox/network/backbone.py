from typing import override

import torch

from .architecture import YoloxArchitecture
from .cross_stage_partial import CrossStagePartial
from .depthwise_convolution import DepthwiseConvolution
from .focus import Focus
from .spatial_pyramid_pooling import SpatialPyramidPooling


class YoloxBackbone(torch.nn.Module):
    """
    CSPDarknet: features of an image at strides 8, 16 and 32.
    """

    def __init__(self, architecture: YoloxArchitecture) -> None:
        """
        Parameters
        ----------
        architecture : YoloxArchitecture
            Size of the network.
        """
        super().__init__()
        base: int = architecture.base_channels
        blocks: int = architecture.block_count
        self.stem: Focus = Focus(base)
        self.dark2: torch.nn.Sequential = self._stage(architecture, base, blocks)
        self.dark3: torch.nn.Sequential = self._stage(architecture, base * 2, blocks * 3)
        self.dark4: torch.nn.Sequential = self._stage(architecture, base * 4, blocks * 3)
        self.dark5: torch.nn.Sequential = torch.nn.Sequential(
            DepthwiseConvolution.spatial(base * 8, base * 16, 2, is_depthwise=architecture.is_depthwise),
            SpatialPyramidPooling(base * 16),
            CrossStagePartial(base * 16, base * 16, blocks, is_residual=False, is_depthwise=architecture.is_depthwise),
        )

    @override
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract the features of images of shape (B, 3, H, W), the finest first.
        """
        fine: torch.Tensor = self.dark3(self.dark2(self.stem(images)))
        middle: torch.Tensor = self.dark4(fine)
        coarse: torch.Tensor = self.dark5(middle)
        return fine, middle, coarse

    @staticmethod
    def _stage(architecture: YoloxArchitecture, in_channels: int, block_count: int) -> torch.nn.Sequential:
        channels: int = in_channels * 2
        return torch.nn.Sequential(
            DepthwiseConvolution.spatial(in_channels, channels, 2, is_depthwise=architecture.is_depthwise),
            CrossStagePartial(
                channels, channels, block_count, is_residual=True, is_depthwise=architecture.is_depthwise
            ),
        )
