from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import torch
from PIL import Image


class DetectionImageProcessor(Protocol):
    """
    The part of a ``transformers`` object detection image processor the detectors use.

    Resizing and normalization differ per checkpoint (fixed squares for RT-DETR, D-FINE and RF-DETR, the shorter side
    for DETR), and are read from the checkpoint's ``preprocessor_config.json``. The processors of ``transformers`` 5 run
    on torchvision, so tensors are processed on their device, without a round trip through the host.
    """

    def __call__(
        self, *, images: list[Image.Image] | list[torch.Tensor], return_tensors: str, device: torch.device | None
    ) -> Mapping[str, torch.Tensor]:
        """
        Resize and normalize images.

        Parameters
        ----------
        images : list[Image.Image] | list[torch.Tensor]
            RGB images: PIL images, or ``uint8`` tensors of shape (3, H, W).
        return_tensors : str
            ``"pt"`` for PyTorch tensors.
        device : torch.device | None
            Device the images are moved to and processed on; None keeps them where they are.

        Returns
        -------
        Mapping[str, torch.Tensor]
            Model inputs by argument name, among them ``pixel_values`` of shape (B, 3, H, W).
        """
        ...

    def save_pretrained(self, save_directory: Path) -> object:
        """
        Save the processor configuration.

        Parameters
        ----------
        save_directory : Path
            Directory receiving ``preprocessor_config.json``.

        Returns
        -------
        object
            Whatever ``transformers`` returns.
        """
        ...
