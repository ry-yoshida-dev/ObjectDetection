from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import overload

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from geometry import Box2DFormat, Boxes2D

from ..labels import LabelSet
from .detection_result import DetectionResult
from .image_size import ImageSize


@dataclass(frozen=True, eq=False)
class DetectionBatch(Sequence[DetectionResult]):
    """
    Detections of a batch of images on the host, packed into one array per field with the row range of each image.

    The detections of image ``i`` are the rows ``offsets[i]:offsets[i + 1]`` (compressed sparse rows), so every
    operation (filtering, sorting within images, format conversion, suppression, crops for a second stage) runs once
    over the whole batch instead of once per image. A batch is also the ``Sequence`` of its images'
    ``DetectionResult``s: ``len`` counts images, and indexing or iterating gives each image's result as views of the
    packed arrays, without copying.

    The device-side ``DetectionTensors`` keeps a fixed number of rows per image with a validity mask instead, because
    dropping rows there would make the host wait for the device; once on the host, packing costs nothing and keeps
    only the detections.

    Attributes
    ----------
    boxes : Boxes2D
        Boxes of every detection in absolute pixel coordinates of its image, shape (N, 4), in the format the
        detector's post-processing produces; ``boxes.box_format`` tells which.
    confidences : Float64Array
        Confidence of each detection in ``[0, 1]``, shape (N,).
    class_indices : Int64Array
        Contiguous index of each detection's category in ``label_set``, shape (N,).
    offsets : Int64Array
        Row where the detections of each image start, followed by N, shape (B + 1,), non-decreasing from 0.
    image_sizes : tuple[ImageSize, ...]
        Size of each image, length B.
    label_set : LabelSet
        Label set the classes belong to.

    Raises
    ------
    ValueError
        If the array shapes disagree, ``offsets`` does not delimit the rows of ``image_sizes``, or a class index is
        outside the label set.
    """

    boxes: Boxes2D
    confidences: Float64Array
    class_indices: Int64Array
    offsets: Int64Array
    image_sizes: tuple[ImageSize, ...]
    label_set: LabelSet

    def __post_init__(self) -> None:
        detection_count: int = len(self.boxes)
        if self.confidences.shape != (detection_count,):
            raise ValueError(f"confidences must have shape ({detection_count},). got {self.confidences.shape}")
        if self.class_indices.shape != (detection_count,):
            raise ValueError(f"class_indices must have shape ({detection_count},). got {self.class_indices.shape}")
        image_count: int = len(self.image_sizes)
        if self.offsets.shape != (image_count + 1,):
            raise ValueError(f"offsets must have shape ({image_count + 1},). got {self.offsets.shape}")
        if self.offsets[0] != 0 or self.offsets[-1] != detection_count or np.any(np.diff(self.offsets) < 0):
            raise ValueError(f"offsets must rise from 0 to {detection_count}. got {self.offsets}")
        class_count: int = len(self.label_set)
        if detection_count and (self.class_indices.min() < 0 or self.class_indices.max() >= class_count):
            raise ValueError(f"class_indices must be in [0, {class_count}). got {self.class_indices}")

    @classmethod
    def from_counts(
        cls,
        boxes: Boxes2D,
        confidences: Float64Array,
        class_indices: Int64Array,
        counts: Int64Array,
        image_sizes: tuple[ImageSize, ...],
        label_set: LabelSet,
    ) -> "DetectionBatch":
        """
        Build a batch from rows ordered by image and the number of detections of each image.

        Parameters
        ----------
        boxes : Boxes2D
            Boxes of every detection, shape (N, 4), ordered by image.
        confidences : Float64Array
            Confidence of each detection, shape (N,).
        class_indices : Int64Array
            Category index of each detection in ``label_set``, shape (N,).
        counts : Int64Array
            Number of detections of each image, shape (B,), summing to N.
        image_sizes : tuple[ImageSize, ...]
            Size of each image, length B.
        label_set : LabelSet
            Label set the classes belong to.

        Returns
        -------
        DetectionBatch
            The batch.

        Raises
        ------
        ValueError
            If ``counts`` is negative or disagrees with the rows or images.
        """
        if np.any(counts < 0):
            raise ValueError(f"counts must not be negative. got {counts}")
        offsets: Int64Array = np.zeros(len(counts) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        return cls(boxes, confidences, class_indices, offsets, image_sizes, label_set)

    @classmethod
    def empty(
        cls, label_set: LabelSet, image_sizes: tuple[ImageSize, ...], box_format: Box2DFormat = Box2DFormat.XYXY
    ) -> "DetectionBatch":
        """
        Build a batch of images without detections.

        Parameters
        ----------
        label_set : LabelSet
            Label set of the detector.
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
            boxes=Boxes2D.register(value=np.zeros((0, 4), dtype=np.float64), box2d_format=box_format),
            confidences=np.zeros((0,), dtype=np.float64),
            class_indices=np.zeros((0,), dtype=np.int64),
            offsets=np.zeros(len(image_sizes) + 1, dtype=np.int64),
            image_sizes=image_sizes,
            label_set=label_set,
        )

    @classmethod
    def from_results(cls, results: Sequence[DetectionResult]) -> "DetectionBatch":
        """
        Pack the results of several images into one batch.

        Parameters
        ----------
        results : Sequence[DetectionResult]
            Results of one label set; boxes in another format than the first result's are converted to it.

        Returns
        -------
        DetectionBatch
            The results in their order.

        Raises
        ------
        ValueError
            If ``results`` is empty or the results have different label sets.
        """
        if not results:
            raise ValueError("results must contain at least one result.")
        first: DetectionResult = results[0]
        if any(result.label_set is not first.label_set for result in results):
            raise ValueError("results must share one label set.")
        box_format: Box2DFormat = first.box_format
        return cls.from_counts(
            boxes=Boxes2D.register(
                value=np.concatenate([result.with_box_format(box_format).box_values for result in results]),
                box2d_format=box_format,
            ),
            confidences=np.concatenate([result.confidences for result in results]).astype(np.float64),
            class_indices=np.concatenate([result.class_indices for result in results]).astype(np.int64),
            counts=np.array([len(result) for result in results], dtype=np.int64),
            image_sizes=tuple(result.image_size for result in results),
            label_set=first.label_set,
        )

    @classmethod
    def concatenate(cls, parts: Sequence["DetectionBatch"]) -> "DetectionBatch":
        """
        Join several batches into one, in order, e.g. the mini-batches of one call.

        Parameters
        ----------
        parts : Sequence[DetectionBatch]
            Batches of one label set; boxes in another format than the first part's are converted to it.

        Returns
        -------
        DetectionBatch
            The only part itself, or the parts joined.

        Raises
        ------
        ValueError
            If ``parts`` is empty or the parts have different label sets.
        """
        if not parts:
            raise ValueError("parts must contain at least one batch.")
        first: DetectionBatch = parts[0]
        if len(parts) == 1:
            return first
        if any(part.label_set is not first.label_set for part in parts):
            raise ValueError("parts must share one label set.")
        box_format: Box2DFormat = first.box_format
        return cls.from_counts(
            boxes=Boxes2D.register(
                value=np.concatenate([part.with_box_format(box_format).box_values for part in parts]),
                box2d_format=box_format,
            ),
            confidences=np.concatenate([part.confidences for part in parts]),
            class_indices=np.concatenate([part.class_indices for part in parts]),
            counts=np.concatenate([part.counts for part in parts]),
            image_sizes=tuple(size for part in parts for size in part.image_sizes),
            label_set=first.label_set,
        )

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

    @property
    def box_values(self) -> Float64Array:
        """
        Box coordinates in ``box_format``.

        Returns
        -------
        Float64Array
            Boxes, shape (N, 4).
        """
        return np.asarray(self.boxes.value, dtype=np.float64).reshape(-1, 4)

    @property
    def detection_count(self) -> int:
        """
        Number of detections of every image together.

        Returns
        -------
        int
            N.
        """
        return len(self.confidences)

    @property
    def counts(self) -> Int64Array:
        """
        Number of detections of each image.

        Returns
        -------
        Int64Array
            Counts, shape (B,).
        """
        return np.diff(self.offsets)

    @property
    def image_indices(self) -> Int64Array:
        """
        Position of each detection's image in the batch.

        Returns
        -------
        Int64Array
            Non-decreasing image indices, shape (N,).
        """
        return np.repeat(np.arange(len(self.image_sizes), dtype=np.int64), self.counts)

    @property
    def xyxy(self) -> Float64Array:
        """
        Boxes as absolute corner coordinates, converted in one pass when they are held in another format.

        Returns
        -------
        Float64Array
            Absolute XYXY pixel boxes, shape (N, 4).
        """
        return np.asarray(self.boxes.to_format(Box2DFormat.XYXY), dtype=np.float64).reshape(-1, 4)

    def with_box_format(self, box_format: Box2DFormat) -> "DetectionBatch":
        """
        Convert the boxes of every image to another format in one pass.

        Parameters
        ----------
        box_format : Box2DFormat
            Target format; aliases such as ``CXCYWH`` are held as their canonical format.

        Returns
        -------
        DetectionBatch
            This batch itself when the boxes already have that format, else a converted copy.
        """
        if box_format.standardize_format() is self.box_format.standardize_format():
            return self
        return replace(self, boxes=Boxes2D.register(value=self.boxes.to_format(box_format), box2d_format=box_format))

    @property
    def category_ids(self) -> Int64Array:
        """
        Dataset category id of each detection.

        Returns
        -------
        Int64Array
            Category ids, shape (N,).
        """
        return self.label_set.category_ids[self.class_indices]

    @property
    def class_names(self) -> tuple[str, ...]:
        """
        Canonical class name of each detection.

        Returns
        -------
        tuple[str, ...]
            One name per detection.
        """
        names: tuple[str, ...] = self.label_set.names
        indices: list[int] = self.class_indices.tolist()
        return tuple(names[index] for index in indices)

    def __len__(self) -> int:
        return len(self.image_sizes)

    @overload
    def __getitem__(self, index: int) -> DetectionResult: ...

    @overload
    def __getitem__(self, index: slice) -> "DetectionBatch": ...

    def __getitem__(self, index: int | slice) -> "DetectionResult | DetectionBatch":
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
            return self.select_images(np.arange(len(self), dtype=np.int64)[index])
        image_count: int = len(self)
        if not -image_count <= index < image_count:
            raise IndexError(f"image index must be in [{-image_count}, {image_count}). got {index}")
        position: int = index % image_count
        start: int = int(self.offsets[position])
        stop: int = int(self.offsets[position + 1])
        return DetectionResult(
            boxes=Boxes2D.register(value=self.boxes.value[start:stop], box2d_format=self.box_format),
            confidences=self.confidences[start:stop],
            class_indices=self.class_indices[start:stop],
            label_set=self.label_set,
            image_size=self.image_sizes[position],
        )

    def __iter__(self) -> Iterator[DetectionResult]:
        for position in range(len(self)):
            yield self[position]

    def to_results(self) -> list[DetectionResult]:
        """
        Split the batch into the result of each image, as views of the packed arrays.

        Returns
        -------
        list[DetectionResult]
            One result per image.
        """
        return list(self)

    def select(self, indices: BoolArray | Int64Array) -> "DetectionBatch":
        """
        Keep a subset of detections; every image stays in the batch, possibly without detections.

        Parameters
        ----------
        indices : BoolArray | Int64Array
            Boolean mask of shape (N,), or integer row indices in any order.

        Returns
        -------
        DetectionBatch
            The selected rows, grouped by image; within an image they keep the order given.
        """
        rows: Int64Array = (
            np.flatnonzero(indices).astype(np.int64) if indices.dtype == np.bool_ else indices.astype(np.int64)
        )
        image_indices: Int64Array = self.image_indices[rows]
        order: Int64Array = np.argsort(image_indices, kind="stable").astype(np.int64)
        rows = rows[order]
        return DetectionBatch.from_counts(
            boxes=Boxes2D.register(value=self.boxes.value[rows].reshape(-1, 4), box2d_format=self.box_format),
            confidences=self.confidences[rows],
            class_indices=self.class_indices[rows],
            counts=np.bincount(image_indices, minlength=len(self)).astype(np.int64),
            image_sizes=self.image_sizes,
            label_set=self.label_set,
        )

    def select_images(self, indices: Sequence[int] | Int64Array) -> "DetectionBatch":
        """
        Keep the images at some positions, in the given order, with their detections.

        Parameters
        ----------
        indices : Sequence[int] | Int64Array
            Image positions; may repeat or reorder.

        Returns
        -------
        DetectionBatch
            The selected images.

        Raises
        ------
        IndexError
            If a position is outside ``range(len(self))``.
        """
        positions: Int64Array = np.asarray(indices, dtype=np.int64).reshape(-1)
        if np.any((positions < 0) | (positions >= len(self))):
            raise IndexError(f"image indices must be in [0, {len(self)}). got {positions.tolist()}")
        counts: Int64Array = self.counts[positions]
        starts: Int64Array = np.zeros(len(positions), dtype=np.int64)
        np.cumsum(counts[:-1], out=starts[1:])
        # Each selected row is its source start plus its position among the selected rows.
        rows: Int64Array = np.repeat(self.offsets[positions] - starts, counts) + np.arange(
            int(counts.sum()), dtype=np.int64
        )
        position_list: list[int] = positions.tolist()
        image_sizes: tuple[ImageSize, ...] = tuple(self.image_sizes[position] for position in position_list)
        return DetectionBatch.from_counts(
            boxes=Boxes2D.register(value=self.boxes.value[rows].reshape(-1, 4), box2d_format=self.box_format),
            confidences=self.confidences[rows],
            class_indices=self.class_indices[rows],
            counts=counts,
            image_sizes=image_sizes,
            label_set=self.label_set,
        )

    def filter_by_confidence(self, confidence_threshold: float) -> "DetectionBatch":
        """
        Keep detections whose confidence is at least ``confidence_threshold``.

        Parameters
        ----------
        confidence_threshold : float
            Minimum confidence to keep.

        Returns
        -------
        DetectionBatch
            Filtered detections.
        """
        return self.select(self.confidences >= confidence_threshold)

    def filter_by_class_names(self, class_names: Iterable[str]) -> "DetectionBatch":
        """
        Keep detections of some classes, e.g. ``("person",)`` for top-down pose estimation over every image.

        Parameters
        ----------
        class_names : Iterable[str]
            Canonical names or aliases of the classes to keep.

        Returns
        -------
        DetectionBatch
            Filtered detections, in their order.

        Raises
        ------
        KeyError
            If a name matches no category of the label set.
        """
        return self.select(np.isin(self.class_indices, self.label_set.indices_of(class_names)))

    def sort_by_confidence(self) -> "DetectionBatch":
        """
        Order the detections of each image by descending confidence.

        Returns
        -------
        DetectionBatch
            Sorted detections; ties keep their order.
        """
        order: Int64Array = np.lexsort((-self.confidences, self.image_indices)).astype(np.int64)
        return self.select(order)

    def suppress(self, iou_threshold: float, *, is_class_agnostic: bool = False) -> "DetectionBatch":
        """
        Remove boxes overlapping a more confident box of the same image (and class) with one suppression call.

        Every image, or every class of every image, is its own group of one ``torchvision.ops.batched_nms`` call,
        so the whole batch is suppressed at once; the kept rows stay in their order. Needs ``torch``, imported here.

        Parameters
        ----------
        iou_threshold : float
            IoU above which the less confident box is removed, in ``[0, 1]``.
        is_class_agnostic : bool
            Whether boxes of different classes suppress each other too.

        Returns
        -------
        DetectionBatch
            The kept detections.

        Raises
        ------
        ValueError
            If ``iou_threshold`` is outside ``[0, 1]``.
        """
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in [0, 1]. got {iou_threshold}")
        import torch
        from torchvision.ops import batched_nms

        image_indices: Int64Array = self.image_indices
        groups: Int64Array = (
            image_indices if is_class_agnostic else image_indices * len(self.label_set) + self.class_indices
        )
        kept: torch.Tensor = batched_nms(
            torch.from_numpy(np.ascontiguousarray(self.xyxy)),
            torch.from_numpy(np.ascontiguousarray(self.confidences)),
            torch.from_numpy(np.ascontiguousarray(groups)),
            iou_threshold,
        )
        rows: Int64Array = np.sort(kept.numpy()).astype(np.int64)
        return self.select(rows)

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
            f"{self.__class__.__name__}(images={len(self)}, detections={self.detection_count}, "
            + f"box_format={self.box_format.value!r}, label_set={self.label_set.name!r})"
        )
