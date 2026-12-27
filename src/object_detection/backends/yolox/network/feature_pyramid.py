from typing import override

import torch

from .architecture import YoloxArchitecture
from .backbone import YoloxBackbone
from .convolution import Convolution
from .cross_stage_partial import CrossStagePartial
from .depthwise_convolution import DepthwiseConvolution


class YoloxFeaturePyramid(torch.nn.Module):
    """
    PAFPN: the backbone, whose features are passed from coarse to fine and back so that each stride sees the others.
    """

    def __init__(self, architecture: YoloxArchitecture) -> None:
        """
        Parameters
        ----------
        architecture : YoloxArchitecture
            Size of the network.
        """
        super().__init__()
        fine: int = architecture.base_channels * 4
        middle: int = fine * 2
        coarse: int = fine * 4
        is_depthwise: bool = architecture.is_depthwise
        self.backbone: YoloxBackbone = YoloxBackbone(architecture)
        self.lateral_conv0: Convolution = Convolution(coarse, middle, 1)
        self.C3_p4: CrossStagePartial = self._merge(architecture, middle, middle)
        self.reduce_conv1: Convolution = Convolution(middle, fine, 1)
        self.C3_p3: CrossStagePartial = self._merge(architecture, fine, fine)
        self.bu_conv2: Convolution | DepthwiseConvolution = DepthwiseConvolution.spatial(
            fine, fine, 2, is_depthwise=is_depthwise
        )
        self.C3_n3: CrossStagePartial = self._merge(architecture, fine, middle)
        self.bu_conv1: Convolution | DepthwiseConvolution = DepthwiseConvolution.spatial(
            middle, middle, 2, is_depthwise=is_depthwise
        )
        self.C3_n4: CrossStagePartial = self._merge(architecture, middle, coarse)

    @override
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract the features of images of shape (B, 3, H, W) at strides 8, 16 and 32.
        """
        fine, middle, coarse = self.backbone(images)
        coarse_lateral: torch.Tensor = self.lateral_conv0(coarse)
        middle_down: torch.Tensor = self.C3_p4(torch.cat((self._enlarged(coarse_lateral), middle), 1))
        middle_lateral: torch.Tensor = self.reduce_conv1(middle_down)
        fine_out: torch.Tensor = self.C3_p3(torch.cat((self._enlarged(middle_lateral), fine), 1))
        middle_out: torch.Tensor = self.C3_n3(torch.cat((self.bu_conv2(fine_out), middle_lateral), 1))
        coarse_out: torch.Tensor = self.C3_n4(torch.cat((self.bu_conv1(middle_out), coarse_lateral), 1))
        return fine_out, middle_out, coarse_out

    @staticmethod
    def _merge(architecture: YoloxArchitecture, half_channels: int, out_channels: int) -> CrossStagePartial:
        return CrossStagePartial(
            half_channels * 2,
            out_channels,
            architecture.block_count,
            is_residual=False,
            is_depthwise=architecture.is_depthwise,
        )

    @staticmethod
    def _enlarged(features: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(features, scale_factor=2.0, mode="nearest")
