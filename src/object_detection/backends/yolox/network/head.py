from typing import override

import torch

from .architecture import YoloxArchitecture
from .convolution import Convolution
from .depthwise_convolution import DepthwiseConvolution


class YoloxHead(torch.nn.Module):
    """
    Predicts one box, its objectness and its class scores at every position of the features of each stride.
    """

    def __init__(self, architecture: YoloxArchitecture, class_count: int) -> None:
        """
        Parameters
        ----------
        architecture : YoloxArchitecture
            Size of the network.
        class_count : int
            Number of classes.
        """
        super().__init__()
        channels: int = architecture.base_channels * 4
        strides: tuple[int, ...] = (1, 2, 4)
        self.stems: torch.nn.ModuleList = torch.nn.ModuleList(
            Convolution(channels * multiple, channels, 1) for multiple in strides
        )
        self.cls_convs: torch.nn.ModuleList = torch.nn.ModuleList(self._branch(architecture) for _ in strides)
        self.reg_convs: torch.nn.ModuleList = torch.nn.ModuleList(self._branch(architecture) for _ in strides)
        self.cls_preds: torch.nn.ModuleList = self._predictors(channels, class_count, len(strides))
        self.reg_preds: torch.nn.ModuleList = self._predictors(channels, 4, len(strides))
        self.obj_preds: torch.nn.ModuleList = self._predictors(channels, 1, len(strides))

    @override
    def forward(self, features: tuple[torch.Tensor, ...]) -> torch.Tensor:
        """
        Predict (box, objectness, class scores) of shape (B, N, 5 + classes), the finest stride first, row by row.
        """
        predictions: list[torch.Tensor] = []
        for level, values in enumerate(features):
            stem: torch.Tensor = self.stems[level](values)
            box_features: torch.Tensor = self.reg_convs[level](stem)
            scores: torch.Tensor = torch.cat(
                (self.obj_preds[level](box_features), self.cls_preds[level](self.cls_convs[level](stem))), 1
            )
            predictions.append(torch.cat((self.reg_preds[level](box_features), scores.sigmoid()), 1).flatten(2))
        return torch.cat(predictions, 2).transpose(1, 2)

    @staticmethod
    def _branch(architecture: YoloxArchitecture) -> torch.nn.Sequential:
        channels: int = architecture.base_channels * 4
        return torch.nn.Sequential(
            *(
                DepthwiseConvolution.spatial(channels, channels, is_depthwise=architecture.is_depthwise)
                for _ in range(2)
            )
        )

    @staticmethod
    def _predictors(channels: int, out_channels: int, count: int) -> torch.nn.ModuleList:
        return torch.nn.ModuleList(torch.nn.Conv2d(channels, out_channels, 1) for _ in range(count))
