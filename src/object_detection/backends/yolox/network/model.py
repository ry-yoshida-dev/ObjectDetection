from collections.abc import Mapping
from typing import ClassVar, Self, override

import torch

from .architecture import YoloxArchitecture
from .feature_pyramid import YoloxFeaturePyramid
from .head import YoloxHead


class YoloxNetwork(torch.nn.Module):
    """
    YOLOX as a PyTorch module, with the outputs of the ONNX files its authors publish, so ``YoloxDetector`` reads both
    alike. Parameters have the names of the checkpoints of the YOLOX repository and of ByteTrack.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = ("images",)
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("output",)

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
        self.backbone: YoloxFeaturePyramid = YoloxFeaturePyramid(architecture)
        self.head: YoloxHead = YoloxHead(architecture, class_count)

    @classmethod
    def from_state(cls, state: Mapping[str, torch.Tensor], architecture: YoloxArchitecture, class_count: int) -> Self:
        """
        Create the network with the parameters of a checkpoint.

        Parameters
        ----------
        state : Mapping[str, torch.Tensor]
            Parameters by name.
        architecture : YoloxArchitecture
            Size of the network.
        class_count : int
            Number of classes.

        Returns
        -------
        Self
            Network holding the tensors of ``state``.

        Raises
        ------
        ValueError
            If the parameters are those of another architecture or number of classes.
        """
        # Created without memory, since every parameter is replaced.
        with torch.device("meta"):
            network: Self = cls(architecture, class_count)
        expected: dict[str, torch.Size] = {name: tensor.shape for name, tensor in network.state_dict().items()}
        given: dict[str, torch.Size] = {name: tensor.shape for name, tensor in state.items()}
        mismatches: list[str] = sorted(
            name for name in expected.keys() | given.keys() if expected.get(name) != given.get(name)
        )
        if mismatches:
            raise ValueError(
                f"the checkpoint is not YOLOX {architecture} with {class_count} classes; {len(mismatches)} parameters "
                + f"differ: {mismatches[:3]}"
            )
        network.load_state_dict(state, assign=True)
        return network

    @override
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Predict at every grid cell.

        Parameters
        ----------
        images : torch.Tensor
            Normalized images of shape (B, 3, H, W), H and W multiples of 32.

        Returns
        -------
        torch.Tensor
            Undecoded box, objectness and class scores of each cell, shape (B, N, 5 + classes).
        """
        predictions: torch.Tensor = self.head(self.backbone(images))
        return predictions
