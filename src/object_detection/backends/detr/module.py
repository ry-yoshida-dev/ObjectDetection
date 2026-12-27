from collections.abc import Mapping
from typing import ClassVar

import torch


class DetrModule(torch.nn.Module):
    """
    A ``transformers`` detection model reduced to one input and two outputs: the model PyTorch runs and
    ``DetectorExporter`` writes to ONNX, so every runtime gives ``DetrDetector`` the same outputs.
    """

    PIXEL_VALUES: ClassVar[str] = "pixel_values"
    LOGITS: ClassVar[str] = "logits"
    PRED_BOXES: ClassVar[str] = "pred_boxes"
    INPUT_NAMES: ClassVar[tuple[str, ...]] = (PIXEL_VALUES,)
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = (LOGITS, PRED_BOXES)

    def __init__(self, model: torch.nn.Module) -> None:
        """
        Parameters
        ----------
        model : torch.nn.Module
            Model taking ``pixel_values`` and returning ``logits`` and ``pred_boxes`` by name.
        """
        super().__init__()
        self.model: torch.nn.Module = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Score every query of a batch.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Processed images of one size, shape (B, 3, H, W).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Logits, shape (B, Q, K), and normalized (cx, cy, w, h) boxes, shape (B, Q, 4).
        """
        outputs: Mapping[str, torch.Tensor] = self.model(pixel_values=pixel_values)
        return outputs[self.LOGITS], outputs[self.PRED_BOXES]
