from typing import ClassVar

import torch

from .detection_model_output import DetectionModelOutput


class DetectionGraph(torch.nn.Module):
    """
    A ``transformers`` object detection model as a graph from pixels to the logits and boxes of every query.

    This is the graph PyTorch runs and the one exported to ONNX, so every runtime produces the same two outputs.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = ("pixel_values",)
    OUTPUT_NAMES: ClassVar[tuple[str, ...]] = ("logits", "pred_boxes")

    def __init__(self, model: torch.nn.Module) -> None:
        """
        Parameters
        ----------
        model : torch.nn.Module
            Model taking ``pixel_values`` and returning ``logits`` and ``pred_boxes``.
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
            Logits, shape (B, Q, K), and normalized CXCYWH boxes, shape (B, Q, 4).
        """
        outputs: DetectionModelOutput = self.model(pixel_values=pixel_values)
        return outputs.logits, outputs.pred_boxes
