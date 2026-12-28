from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self, overload, override

import numpy as np
from array_type import Float64Array, Int64Array
from array_utility import RowGroups
from geometry import Box2DFormat, Boxes2D

from ...classes import ClassSet
from ..array import DetectionRows
from .single_image import DetectionResult

if TYPE_CHECKING:
    # image_tools loads PyTorch, which these results do without.
    from image_tools import ImageSize


@dataclass(frozen=True, eq=False)
class DetectionBatch(DetectionRows, Sequence[DetectionResult]):
    """
    Detections of many images in one array per field, the main output of a detector on the host.

    ``ObjectDetector.detect_images`` returns it, so that filtering, sorting, suppression and crops for a second stage
    run once over all images instead of once per image. ``row_groups`` tells which rows belong to which image, and any
    number of further arrays with one row per detection share it. A batch is also the ``Sequence`` of its images'
    ``DetectionResult``s: ``len`` counts images, and indexing or iterating views the arrays without copying.

    Attributes
    ----------
    row_groups : RowGroups
        Rows of each image: group ``i`` holds the detections of image ``i``.
    image_sizes : tuple[ImageSize, ...]
        Size of each image, length B.

    Raises
    ------
    ValueError
        If ``row_groups`` does not divide the N rows among the B images.
    """

    row_groups: RowGroups
    image_sizes: tuple[ImageSize, ...]

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        expected: tuple[int, int] = (len(self.image_sizes), len(self.confidences))
        if (self.row_groups.group_count, self.row_groups.row_count) != expected:
            raise ValueError(
                f"row_groups must divide {expected[1]} detections among {expected[0]} images. "
                + f"got {self.row_groups.row_count} among {self.row_groups.group_count}"
            )

    @classmethod
    def empty(
        cls, class_set: ClassSet, image_sizes: tuple[ImageSize, ...], box_format: Box2DFormat = Box2DFormat.XYXY
    ) -> DetectionBatch:
        """
        Build a batch of images without detections.

        Parameters
        ----------
        class_set : ClassSet
            Class set of the detector.
        image_sizes : tuple[ImageSize, ...]
            Size of each image.
        box_format : Box2DFormat
            Format of the (empty) boxes.

        Returns
        -------
        DetectionBatch
            Batch with zero detections.
        """
        return cls(
            boxes=Boxes2D(np.zeros((0, 4), dtype=np.float64), box_format),
            confidences=np.zeros(0, dtype=np.float64),
            class_indices=np.zeros(0, dtype=np.int64),
            class_set=class_set,
            row_groups=RowGroups.from_counts(np.zeros(len(image_sizes), dtype=np.int64)),
            image_sizes=image_sizes,
        )

    @classmethod
    def from_results(cls, results: Sequence[DetectionResult]) -> DetectionBatch:
        """
        Pack the results of single images into one batch.

        Parameters
        ----------
        results : Sequence[DetectionResult]
            Results of one class set; boxes in another format than the first result's are converted to it.

        Returns
        -------
        DetectionBatch
            The results in their order.

        Raises
        ------
        ValueError
            If ``results`` is empty or the results have different class sets.
        """
        counts: Int64Array = np.array([len(result) for result in results], dtype=np.int64)
        return cls._joined(results, RowGroups.from_counts(counts), tuple(result.image_size for result in results))

    @classmethod
    def concatenate(cls, parts: Sequence[DetectionBatch]) -> DetectionBatch:
        """
        Join several batches into one, in order, e.g. the mini-batches of one call.

        Parameters
        ----------
        parts : Sequence[DetectionBatch]
            Batches of one class set; boxes in another format than the first part's are converted to it.

        Returns
        -------
        DetectionBatch
            The only part itself, or the parts joined.

        Raises
        ------
        ValueError
            If ``parts`` is empty or the parts have different class sets.
        """
        if len(parts) == 1:
            return parts[0]
        row_groups: RowGroups = RowGroups.concatenate([part.row_groups for part in parts])
        return cls._joined(parts, row_groups, tuple(size for part in parts for size in part.image_sizes))

    @property
    @override
    def image_indices(self) -> Int64Array:
        """
        Position of each detection's image in the batch.

        Returns
        -------
        Int64Array
            Read-only, non-decreasing image indices, shape (N,).
        """
        return self.row_groups.group_indices

    @override
    def __len__(self) -> int:
        return len(self.image_sizes)

    @overload
    def __getitem__(self, index: int) -> DetectionResult: ...

    @overload
    def __getitem__(self, index: slice) -> DetectionBatch: ...

    @override
    def __getitem__(self, index: int | slice) -> DetectionResult | DetectionBatch:
        """
        Give the result of one image, or the batch of a range of images.

        Parameters
        ----------
        index : int | slice
            Image position, negative from the end, or a slice of positions.

        Returns
        -------
        DetectionResult | DetectionBatch
            For an integer, the image's result as views of the packed arrays; for a slice, a batch of those images.

        Raises
        ------
        IndexError
            If an integer is outside the batch.
        """
        if isinstance(index, slice):
            _, selected = self.select_images(np.arange(len(self), dtype=np.int64)[index])
            return selected
        position: int = index + len(self) if index < 0 else index
        rows: slice = self.row_groups.rows_of(position)
        return DetectionResult(
            boxes=self.boxes[rows],
            confidences=self.confidences[rows],
            class_indices=self.class_indices[rows],
            class_set=self.class_set,
            image_size=self.image_sizes[position],
        )

    @override
    def __iter__(self) -> Iterator[DetectionResult]:
        for position in range(len(self)):
            yield self[position]

    def select_images(self, images: Sequence[int] | Int64Array) -> tuple[Int64Array, DetectionBatch]:
        """
        Keep some images with all their detections, in the given order.

        Parameters
        ----------
        images : Sequence[int] | Int64Array
            Image positions; may repeat or reorder.

        Returns
        -------
        tuple[Int64Array, DetectionBatch]
            The rows kept, with which arrays of one row per detection follow as ``array[rows]``, and the batch of the
            selected images.

        Raises
        ------
        IndexError
            If a position is outside ``range(len(self))``.
        """
        positions: Int64Array = np.asarray(images, dtype=np.int64).reshape(-1)
        kept: list[int] = positions.tolist()
        rows, row_groups = self.row_groups.select_groups(positions)
        return rows, DetectionBatch(
            boxes=self.boxes[rows],
            confidences=self.confidences[rows],
            class_indices=self.class_indices[rows],
            class_set=self.class_set,
            row_groups=row_groups,
            image_sizes=tuple(self.image_sizes[position] for position in kept),
        )

    def roi_boxes(self) -> Float64Array:
        """
        Boxes in the layout of ``torchvision.ops.roi_align``, e.g. to crop every person of the batch for a pose model.

        Returns
        -------
        Float64Array
            Rows of (image index, x1, y1, x2, y2), shape (N, 5).
        """
        return np.concatenate([self.image_indices.astype(np.float64)[:, None], self.xyxy], axis=1)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(images={len(self)}, detections={len(self.confidences)}, "
            + f"box_format={self.boxes.box_format.value!r}, class_set={self.class_set})"
        )

    @classmethod
    def _joined(
        cls, parts: Sequence[DetectionRows], row_groups: RowGroups, image_sizes: tuple[ImageSize, ...]
    ) -> DetectionBatch:
        if not parts:
            raise ValueError("at least one result is required.")
        class_set: ClassSet = parts[0].class_set
        if any(part.class_set != class_set for part in parts):
            raise ValueError("the detections to join must share one class set.")
        return cls(
            boxes=Boxes2D.concatenate([part.boxes for part in parts]),
            confidences=np.concatenate([part.confidences for part in parts]),
            class_indices=np.concatenate([part.class_indices for part in parts]),
            class_set=class_set,
            row_groups=row_groups,
            image_sizes=image_sizes,
        )

    @override
    def _with_rows(
        self,
        boxes: Boxes2D[Float64Array],
        confidences: Float64Array,
        class_indices: Int64Array,
        image_indices: Int64Array,
    ) -> Self:
        return replace(
            self,
            boxes=boxes,
            confidences=confidences,
            class_indices=class_indices,
            row_groups=RowGroups.from_group_indices(image_indices, len(self)),
        )
