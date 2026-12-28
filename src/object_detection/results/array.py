from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import ClassVar, Self

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from geometry import Box2DFormat, Boxes2D

from ..classes import ClassSet


@dataclass(frozen=True, eq=False)
class DetectionRows(ABC):
    """
    Detections as NumPy arrays with one row per detection: what the detections of a batch and of one image share.

    Every way to drop or reorder detections is a ``rows_...`` method giving the rows to keep, in their new order, and
    ``select`` applies them. Whatever else a model says about each detection, such as an embedding or keypoints, is
    held next to the detections in an array with the same rows and follows by plain indexing::

        rows = detections.rows_after_suppression(0.6)
        detections, embeddings = detections.select(rows), embeddings[rows]

    Attributes
    ----------
    boxes : Boxes2D[Float64Array]
        Box of each detection in absolute pixels of its image, shape (N, 4), in the format the detector produces;
        ``boxes.box_format`` tells which.
    confidences : Float64Array
        Confidence of each detection in ``[0, 1]``, shape (N,).
    class_indices : Int64Array
        Class index of each detection in ``class_set``, shape (N,), comparable with the dataset's enum:
        ``class_indices == Coco80Class.PERSON``.
    class_set : ClassSet
        Class set the classes belong to.

    Raises
    ------
    ValueError
        If the arrays do not have one row per detection or a class index is outside the class set.
    """

    SUPPRESSION_LIMIT: ClassVar[float] = 1e7
    """Pixels from the origin beyond which suppression takes coordinates as this far away."""

    boxes: Boxes2D[Float64Array]
    confidences: Float64Array
    class_indices: Int64Array
    class_set: ClassSet

    def __post_init__(self) -> None:
        rows: tuple[int, ...] = self.boxes.value.shape[:-1]
        if len(rows) != 1:
            raise ValueError(f"boxes must have shape (N, 4). got {self.boxes.value.shape}")
        if self.confidences.shape != rows:
            raise ValueError(f"confidences must have shape {rows}. got {self.confidences.shape}")
        if self.class_indices.shape != rows:
            raise ValueError(f"class_indices must have shape {rows}. got {self.class_indices.shape}")
        class_count: int = len(self.class_set)
        if rows[0] and (self.class_indices.min() < 0 or self.class_indices.max() >= class_count):
            raise ValueError(f"class_indices must be in [0, {class_count}). got {self.class_indices}")

    @property
    @abstractmethod
    def image_indices(self) -> Int64Array:
        """
        Position of each detection's image in the batch.

        Returns
        -------
        Int64Array
            Non-decreasing image indices, shape (N,); zeros for the detections of one image.
        """

    @property
    def xyxy(self) -> Float64Array:
        """
        Boxes as absolute corner coordinates.

        Boxes held in another format are converted on every access, so keep the array instead of reading it in a loop.

        Returns
        -------
        Float64Array
            XYXY pixel boxes, shape (N, 4); not a copy when the boxes already hold corners.
        """
        return self.boxes.to_format(Box2DFormat.XYXY)

    @property
    def category_ids(self) -> Int64Array:
        """
        Id the dataset's annotation files give the class of each detection, e.g. to write COCO result files.

        They differ from ``class_indices``: for COCO they are ``Coco90Class`` values, not ``Coco80Class`` ones.

        Returns
        -------
        Int64Array
            Category ids, shape (N,).
        """
        return self.class_set.category_ids()[self.class_indices]

    @property
    def class_names(self) -> tuple[str, ...]:
        """
        Class name of each detection.

        Returns
        -------
        tuple[str, ...]
            One name per detection.
        """
        names: tuple[str, ...] = self.class_set.labels()
        indices: list[int] = self.class_indices.tolist()
        return tuple(names[index] for index in indices)

    def with_box_format(self, box_format: Box2DFormat) -> Self:
        """
        Hold the boxes in another format, converted in one pass.

        Parameters
        ----------
        box_format : Box2DFormat
            Target format; aliases such as ``CXCYWH`` are held as their canonical format.

        Returns
        -------
        Self
            These detections themselves when the boxes already have that format, else a converted copy.
        """
        boxes: Boxes2D[Float64Array] = self.boxes.with_format(box_format)
        return self if boxes is self.boxes else replace(self, boxes=boxes)

    def rows_with_confidence(self, minimum: float) -> Int64Array:
        """
        Rows of the detections that are confident enough.

        Parameters
        ----------
        minimum : float
            Lowest confidence to keep.

        Returns
        -------
        Int64Array
            Rows for ``select``, in their order.
        """
        return np.flatnonzero(self.confidences >= minimum).astype(np.int64)

    def rows_of_classes(self, class_names: Iterable[str]) -> Int64Array:
        """
        Rows of the detections of some classes, e.g. ``["person"]`` before top-down pose estimation.

        Parameters
        ----------
        class_names : Iterable[str]
            Names or aliases of the classes to keep.

        Returns
        -------
        Int64Array
            Rows for ``select``, in their order.

        Raises
        ------
        KeyError
            If a name matches no class of the class set.
        """
        return np.flatnonzero(np.isin(self.class_indices, self.class_set.indices_of(class_names))).astype(np.int64)

    def rows_by_confidence(self) -> Int64Array:
        """
        Every row, those of each image by descending confidence.

        Returns
        -------
        Int64Array
            Rows for ``select``; ties keep their order.
        """
        return np.lexsort((-self.confidences, self.image_indices)).astype(np.int64)

    def rows_after_suppression(self, iou_threshold: float, *, is_class_agnostic: bool = False) -> Int64Array:
        """
        Rows whose box no more confident box of the same image (and class) overlaps, found for all images in one call.

        Non-maximum suppression runs on the CPU through ``torchvision.ops.batched_nms``, imported here. A box with a
        coordinate that is not a number is kept and removes none.

        Parameters
        ----------
        iou_threshold : float
            IoU above which the less confident box is left out, in ``[0, 1]``.
        is_class_agnostic : bool
            Whether boxes of different classes suppress each other too.

        Returns
        -------
        Int64Array
            Rows for ``select``, in their order.

        Raises
        ------
        ValueError
            If ``iou_threshold`` is outside ``[0, 1]``.
        """
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in [0, 1]. got {iou_threshold}")
        import torch
        from torchvision.ops import batched_nms

        groups: Int64Array = self.image_indices
        if not is_class_agnostic:
            groups = groups * len(self.class_set) + self.class_indices
        # One infinite or huge coordinate would take the precision of every other box of the batch in the shift below.
        xyxy: Float64Array = np.clip(self.xyxy, -self.SUPPRESSION_LIMIT, self.SUPPRESSION_LIMIT)
        xyxy[np.isnan(xyxy).any(axis=1)] = 0.0
        # batched_nms moves the groups apart by the largest coordinate, which only separates boxes without negative
        # ones. torch.tensor copies, since it has no read-only tensors and these arrays may be read-only views.
        kept: torch.Tensor = batched_nms(
            torch.tensor(xyxy - xyxy.min(initial=0.0)),
            torch.tensor(self.confidences),
            torch.tensor(groups),
            iou_threshold,
        )
        return np.sort(kept.numpy()).astype(np.int64)

    def select(self, rows: Int64Array | BoolArray) -> Self:
        """
        Keep some detections; every image stays, possibly without detections.

        Row ``i`` of the result is row ``rows[i]`` of these detections, so any array with one row per detection
        follows as ``array[rows]``.

        Parameters
        ----------
        rows : Int64Array | BoolArray
            Rows to keep, as a ``rows_...`` method gives them, or a mask of shape (N,). Within an image they may be in
            any order.

        Returns
        -------
        Self
            The selected detections, with boxes in the same format.

        Raises
        ------
        ValueError
            If the rows of an image do not follow those of the images before it; ``row_groups.select`` of a batch
            orders any rows by image.
        IndexError
            If a row does not exist, negative ones included, or a mask has another length.
        """
        if rows.dtype != np.bool_ and np.any(rows < 0):
            raise IndexError(f"rows must be in [0, {len(self.confidences)}). got {rows[rows < 0]}")
        return self._with_rows(
            self.boxes[rows], self.confidences[rows], self.class_indices[rows], self.image_indices[rows]
        )

    @abstractmethod
    def _with_rows(
        self,
        boxes: Boxes2D[Float64Array],
        confidences: Float64Array,
        class_indices: Int64Array,
        image_indices: Int64Array,
    ) -> Self:
        """
        Build the same kind of detections, of the same images, from other rows.
        """
