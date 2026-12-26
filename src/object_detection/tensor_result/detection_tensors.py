from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
import torch
from array_type import BoolArray, Float64Array
from geometry import Box2DFormat, Boxes2D

from ..labels import LabelSet
from ..result import DetectionResult, ImageSize
from .box_tensor_conversion import BoxTensorConversion
from .packed_detection_tensors import PackedDetectionTensors


@dataclass(frozen=True, eq=False)
class DetectionTensors:
    """
    Detections of a batch of images as tensors on the device that produced them, for GPU pipelines.

    Every image has the same number ``K`` of rows, the ranked candidates of the post-processing, and ``is_valid`` tells
    which rows are detections: those passing the confidence threshold, kept by suppression and non-degenerate after
    clipping to the image. Keeping the shape fixed instead of dropping rows is what lets ranking and thresholding run
    without the host waiting for the device; rows of each image are ordered by descending confidence, so the valid
    rows of an image come first unless suppression removed some in between. ``packed`` keeps only the valid rows (one
    synchronization), and ``to_results`` copies everything to the host once and builds ``DetectionResult``s, equal to
    those of ``ObjectDetector.detect_images``.

    Attributes
    ----------
    boxes : torch.Tensor
        Floating-point boxes in absolute pixel coordinates of each image, shape (B, K, 4), in ``box_format``.
    box_format : Box2DFormat
        Format of ``boxes``, the one the detector's post-processing produces.
    confidences : torch.Tensor
        Confidence of each row in ``[0, 1]``, shape (B, K).
    class_indices : torch.Tensor
        Contiguous index of each row's category in ``label_set``, int64, shape (B, K).
    is_valid : torch.Tensor
        Whether each row is a detection, bool, shape (B, K).
    image_sizes : tuple[ImageSize, ...]
        Size of each image, length B.
    label_set : LabelSet
        Label set the classes belong to.

    Raises
    ------
    ValueError
        If the shapes, dtypes or devices of the tensors disagree with each other or with ``image_sizes``. Values are
        not checked, since reading them would synchronize with the device.
    """

    GEOMETRY_FORMATS: ClassVar[frozenset[Box2DFormat]] = frozenset({Box2DFormat.XYXY, Box2DFormat.XYWH})

    boxes: torch.Tensor
    box_format: Box2DFormat
    confidences: torch.Tensor
    class_indices: torch.Tensor
    is_valid: torch.Tensor
    image_sizes: tuple[ImageSize, ...]
    label_set: LabelSet

    def __post_init__(self) -> None:
        if self.boxes.ndim != 3 or self.boxes.shape[2] != 4 or not self.boxes.is_floating_point():
            raise ValueError(
                f"boxes must be floating-point of shape (B, K, 4). got {self.boxes.dtype} {tuple(self.boxes.shape)}"
            )
        rows: tuple[int, int] = (self.boxes.shape[0], self.boxes.shape[1])
        expected: dict[str, tuple[torch.Tensor, torch.dtype | None]] = {
            "confidences": (self.confidences, None),
            "class_indices": (self.class_indices, torch.int64),
            "is_valid": (self.is_valid, torch.bool),
        }
        for name, (tensor, dtype) in expected.items():
            if tuple(tensor.shape) != rows:
                raise ValueError(f"{name} must have shape {rows}. got {tuple(tensor.shape)}")
            if dtype is not None and tensor.dtype != dtype:
                raise ValueError(f"{name} must be {dtype}. got {tensor.dtype}")
            if tensor.device != self.boxes.device:
                raise ValueError(f"{name} must be on {self.boxes.device}. got {tensor.device}")
        if len(self.image_sizes) != rows[0]:
            raise ValueError(f"expected {rows[0]} image sizes. got {len(self.image_sizes)}")

    @classmethod
    def concatenate(cls, parts: Sequence["DetectionTensors"]) -> "DetectionTensors":
        """
        Join the detections of several batches into one, in order.

        Parameters
        ----------
        parts : Sequence[DetectionTensors]
            Batches with the same number of rows per image, box format, label set and device.

        Returns
        -------
        DetectionTensors
            The only part itself, or the parts joined along the image axis.

        Raises
        ------
        ValueError
            If ``parts`` is empty or the parts disagree.
        """
        if not parts:
            raise ValueError("parts must contain at least one batch.")
        first: DetectionTensors = parts[0]
        if len(parts) == 1:
            return first
        for part in parts[1:]:
            if (
                part.boxes.shape[1] != first.boxes.shape[1]
                or part.box_format is not first.box_format
                or part.label_set is not first.label_set
                or part.device != first.device
            ):
                raise ValueError("parts must share their rows per image, box format, label set and device.")
        return cls(
            boxes=torch.cat([part.boxes for part in parts]),
            box_format=first.box_format,
            confidences=torch.cat([part.confidences for part in parts]),
            class_indices=torch.cat([part.class_indices for part in parts]),
            is_valid=torch.cat([part.is_valid for part in parts]),
            image_sizes=tuple(size for part in parts for size in part.image_sizes),
            label_set=first.label_set,
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        """
        Shape of ``boxes``.

        Returns
        -------
        tuple[int, int, int]
            (B, K, 4).
        """
        batch, rows, columns = self.boxes.shape
        return (batch, rows, columns)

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
        return len(self.image_sizes)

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
            Boxes of shape (B, K, 4); ``boxes`` itself when the formats agree.
        """
        return BoxTensorConversion.convert(self.boxes, self.box_format, box_format)

    def to(self, device: torch.device | str, *, is_non_blocking: bool = False) -> "DetectionTensors":
        """
        Move the detections to another device.

        Parameters
        ----------
        device : torch.device | str
            Target device.
        is_non_blocking : bool
            Whether copies between pinned host memory and a GPU may run asynchronously.

        Returns
        -------
        DetectionTensors
            This instance when already on ``device``, else a copy there.
        """
        target: torch.device = torch.device(device)
        if target == self.device:
            return self
        return replace(
            self,
            boxes=self.boxes.to(target, non_blocking=is_non_blocking),
            confidences=self.confidences.to(target, non_blocking=is_non_blocking),
            class_indices=self.class_indices.to(target, non_blocking=is_non_blocking),
            is_valid=self.is_valid.to(target, non_blocking=is_non_blocking),
        )

    def select_images(self, indices: Sequence[int]) -> "DetectionTensors":
        """
        Keep the detections of some images, in the given order.

        Parameters
        ----------
        indices : Sequence[int]
            Positions of the images to keep; may repeat or reorder.

        Returns
        -------
        DetectionTensors
            This instance when ``indices`` lists every image in order, else the selected images.

        Raises
        ------
        IndexError
            If an index is outside ``range(len(self))``.
        """
        if any(not 0 <= index < len(self) for index in indices):
            raise IndexError(f"image indices must be in [0, {len(self)}). got {list(indices)}")
        if list(indices) == list(range(len(self))):
            return self
        positions: torch.Tensor = torch.tensor(list(indices), dtype=torch.int64, device=self.device)
        return replace(
            self,
            boxes=self.boxes.index_select(0, positions),
            confidences=self.confidences.index_select(0, positions),
            class_indices=self.class_indices.index_select(0, positions),
            is_valid=self.is_valid.index_select(0, positions),
            image_sizes=tuple(self.image_sizes[index] for index in indices),
        )

    def packed(self) -> PackedDetectionTensors:
        """
        Keep only the valid rows, flattened across images, still on the device.

        Finding the valid rows makes the host wait for the device once, since the number of detections decides the
        shape of the result.

        Returns
        -------
        PackedDetectionTensors
            Detections ordered by image, then as they are ordered here.
        """
        image_indices, rows = self.is_valid.nonzero(as_tuple=True)
        return PackedDetectionTensors(
            boxes=self.boxes[image_indices, rows],
            box_format=self.box_format,
            confidences=self.confidences[image_indices, rows],
            class_indices=self.class_indices[image_indices, rows],
            image_indices=image_indices,
            image_sizes=self.image_sizes,
            label_set=self.label_set,
        )

    def to_results(self) -> list[DetectionResult]:
        """
        Copy the detections to the host in one transfer and build one ``DetectionResult`` per image.

        Boxes keep ``box_format`` when ``geometry.Boxes2D`` holds it (XYXY, XYWH and their aliases); other formats are
        converted to XYXY on the device first.

        Returns
        -------
        list[DetectionResult]
            One result per image, with the valid rows in their order.
        """
        result_format: Box2DFormat = (
            self.box_format if self.box_format.standardize_format() in self.GEOMETRY_FORMATS else Box2DFormat.XYXY
        )
        # One float64 tensor carries every field, exactly, so the host waits for a single copy.
        host: Float64Array = (
            torch.cat(
                [
                    self.boxes_in(result_format).double(),
                    self.confidences.double().unsqueeze(-1),
                    self.class_indices.double().unsqueeze(-1),
                    self.is_valid.double().unsqueeze(-1),
                ],
                dim=-1,
            )
            .cpu()
            .numpy()
        )
        results: list[DetectionResult] = []
        for image, image_size in enumerate(self.image_sizes):
            rows: Float64Array = host[image]
            is_kept: BoolArray = rows[:, 6] > 0.5
            results.append(
                DetectionResult(
                    boxes=Boxes2D.register(value=rows[is_kept, :4], box2d_format=result_format),
                    confidences=rows[is_kept, 4],
                    class_indices=rows[is_kept, 5].astype(np.int64),
                    label_set=self.label_set,
                    image_size=image_size,
                )
            )
        return results
