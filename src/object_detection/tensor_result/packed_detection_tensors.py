from dataclasses import dataclass

import numpy as np
import torch
from array_type import Float64Array
from geometry import Box2dConverter, Box2DFormat, Boxes2D

from ..labels import LabelSet
from ..result import DetectionBatch, ImageSize


@dataclass(frozen=True, eq=False)
class PackedDetectionTensors:
    """
    Detections of a batch of images flattened into one row per detection, on the device, with the image of each row.

    This is the layout of ``torchvision.ops.roi_align`` and of most crop-based second stages, such as top-down pose
    estimation on the people a detector found: ``roi_boxes`` feeds them without leaving the device.

    Attributes
    ----------
    boxes : torch.Tensor
        Floating-point boxes in absolute pixel coordinates of their image, shape (M, 4), in ``box_format``.
    box_format : Box2DFormat
        Format of ``boxes``.
    confidences : torch.Tensor
        Confidence of each detection in ``[0, 1]``, shape (M,).
    class_indices : torch.Tensor
        Contiguous index of each detection's category in ``label_set``, int64, shape (M,).
    image_indices : torch.Tensor
        Position of each detection's image in the batch, int64, shape (M,), non-decreasing.
    image_sizes : tuple[ImageSize, ...]
        Size of every image of the batch, including images without detections.
    label_set : LabelSet
        Label set the classes belong to.

    Raises
    ------
    ValueError
        If the shapes, dtypes or devices of the tensors disagree. Values are not checked, since reading them would
        synchronize with the device.
    """

    boxes: torch.Tensor
    box_format: Box2DFormat
    confidences: torch.Tensor
    class_indices: torch.Tensor
    image_indices: torch.Tensor
    image_sizes: tuple[ImageSize, ...]
    label_set: LabelSet

    def __post_init__(self) -> None:
        if self.boxes.ndim != 2 or self.boxes.shape[1] != 4 or not self.boxes.is_floating_point():
            raise ValueError(
                f"boxes must be floating-point of shape (M, 4). got {self.boxes.dtype} {tuple(self.boxes.shape)}"
            )
        count: int = self.boxes.shape[0]
        expected: dict[str, tuple[torch.Tensor, torch.dtype | None]] = {
            "confidences": (self.confidences, None),
            "class_indices": (self.class_indices, torch.int64),
            "image_indices": (self.image_indices, torch.int64),
        }
        for name, (tensor, dtype) in expected.items():
            if tuple(tensor.shape) != (count,):
                raise ValueError(f"{name} must have shape ({count},). got {tuple(tensor.shape)}")
            if dtype is not None and tensor.dtype != dtype:
                raise ValueError(f"{name} must be {dtype}. got {tensor.dtype}")
            if tensor.device != self.boxes.device:
                raise ValueError(f"{name} must be on {self.boxes.device}. got {tensor.device}")

    @property
    def device(self) -> torch.device:
        """
        Device every tensor is on.

        Returns
        -------
        torch.device
            Device of ``boxes``.
        """
        return self.boxes.device

    def __len__(self) -> int:
        return self.boxes.shape[0]

    def boxes_in(self, box_format: Box2DFormat) -> torch.Tensor:
        """
        Boxes in a given format, converted on the device only when it differs from ``box_format``.

        Parameters
        ----------
        box_format : Box2DFormat
            Format to return.

        Returns
        -------
        torch.Tensor
            Boxes of shape (M, 4); ``boxes`` itself when the formats agree.
        """
        return Box2dConverter.convert(self.boxes, self.box_format, box_format)

    def roi_boxes(self) -> torch.Tensor:
        """
        Boxes in the layout of ``torchvision.ops.roi_align`` and ``roi_pool``.

        Returns
        -------
        torch.Tensor
            Rows of (image index, x1, y1, x2, y2), shape (M, 5), in the dtype of ``boxes``.
        """
        return torch.cat([self.image_indices.to(self.boxes.dtype).unsqueeze(1), self.boxes_in(Box2DFormat.XYXY)], 1)

    def counts(self) -> torch.Tensor:
        """
        Count the detections of every image on the device, without synchronizing as ``torch.bincount`` does on
        CUDA.

        Returns
        -------
        torch.Tensor
            Counts, int64, shape (B,) for the B images of ``image_sizes``.
        """
        counts: torch.Tensor = torch.zeros(len(self.image_sizes), dtype=torch.int64, device=self.device)
        return counts.scatter_add_(0, self.image_indices, torch.ones_like(self.image_indices))

    def to_batch(self) -> DetectionBatch:
        """
        Copy the detections to the host in one transfer as a ``DetectionBatch``.

        Returns
        -------
        DetectionBatch
            The detections, grouped by image as they are here, with boxes in ``box_format``.
        """
        host: Float64Array = (
            torch.cat(
                [
                    self.boxes.double(),
                    self.confidences.double().unsqueeze(-1),
                    self.class_indices.double().unsqueeze(-1),
                    self.image_indices.double().unsqueeze(-1),
                ],
                dim=-1,
            )
            .cpu()
            .numpy()
        )
        return DetectionBatch.from_counts(
            boxes=Boxes2D.register(value=host[:, :4], box2d_format=self.box_format),
            confidences=host[:, 4],
            class_indices=host[:, 5].astype(np.int64),
            counts=np.bincount(host[:, 6].astype(np.int64), minlength=len(self.image_sizes)).astype(np.int64),
            image_sizes=self.image_sizes,
            label_set=self.label_set,
        )
