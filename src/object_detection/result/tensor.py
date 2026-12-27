from abc import ABC
from dataclasses import dataclass

import torch
from geometry import Box2DFormat, Boxes2D
from image_size import ImageSize

from ..classes import ClassSet


@dataclass(frozen=True, eq=False)
class TensorDetections(ABC):
    """
    Detections of many images as tensors on one device: what the padded and the packed form share.

    Attributes
    ----------
    boxes : Boxes2D[torch.Tensor]
        Floating-point boxes in absolute pixels of each image, shape (..., 4), in the format the detector produces;
        ``boxes.box_format`` tells which.
    confidences : torch.Tensor
        Confidence of each row in ``[0, 1]``, shape (...).
    class_indices : torch.Tensor
        Class index of each row in ``class_set``, e.g. a ``Coco80Class`` value, int64, shape (...).
    class_set : ClassSet
        Class set the classes belong to.
    image_sizes : tuple[ImageSize, ...]
        Size of each image, length B.

    Raises
    ------
    ValueError
        If the shapes, dtypes or devices of the tensors disagree. Values are not checked, since reading them would
        make the host wait for the device.
    """

    boxes: Boxes2D[torch.Tensor]
    confidences: torch.Tensor
    class_indices: torch.Tensor
    class_set: ClassSet
    image_sizes: tuple[ImageSize, ...]

    def __post_init__(self) -> None:
        if not self.boxes.value.is_floating_point():
            raise ValueError(f"boxes must be floating-point. got {self.boxes.value.dtype}")
        self._require("confidences", self.confidences)
        self._require("class_indices", self.class_indices, torch.int64)

    @property
    def device(self) -> torch.device:
        """
        Device every tensor is on.

        Returns
        -------
        torch.device
            Device of ``boxes``.
        """
        return self.boxes.value.device

    @property
    def box_format(self) -> Box2DFormat:
        """
        Format the boxes are held in.

        Returns
        -------
        Box2DFormat
            ``boxes.box_format``.
        """
        return self.boxes.box_format

    def _require(self, name: str, tensor: torch.Tensor, dtype: torch.dtype | None = None) -> None:
        """
        Check that a field has one value per box, on the device of the boxes.
        """
        shape: tuple[int, ...] = tuple(self.boxes.value.shape[:-1])
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}. got {tuple(tensor.shape)}")
        if dtype is not None and tensor.dtype != dtype:
            raise ValueError(f"{name} must be {dtype}. got {tensor.dtype}")
        if tensor.device != self.device:
            raise ValueError(f"{name} must be on {self.device}. got {tensor.device}")
