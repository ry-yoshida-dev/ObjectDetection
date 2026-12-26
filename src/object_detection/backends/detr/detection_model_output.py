from typing import Protocol

import torch


class DetectionModelOutput(Protocol):
    """
    The part of a ``transformers`` object detection output the detectors read.
    """

    @property
    def logits(self) -> torch.Tensor:
        """
        Classifier logits of every query, shape (B, Q, K).
        """
        ...

    @property
    def pred_boxes(self) -> torch.Tensor:
        """
        Boxes of every query as (cx, cy, w, h) relative to the image, shape (B, Q, 4).
        """
        ...
