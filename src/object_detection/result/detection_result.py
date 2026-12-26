from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array, NumericArray
from geometry import Box2D, Box2DFormat, Boxes2D

from ..labels import Category, LabelSet
from .detection import Detection
from .image_size import ImageSize


@dataclass(frozen=True, eq=False)
class DetectionResult:
    """
    Detections of one image, with classes in the categories of the detector's label set.

    Results of checkpoints mapped onto one label set (e.g. ``coco``) share class indices and category ids, so they
    compare and merge directly.

    Attributes
    ----------
    boxes : Boxes2D
        Bounding boxes in absolute pixel coordinates, shape (N, 4), in the format the detector's post-processing
        produces; ``boxes.box_format`` tells which. Nothing converts them unless asked: ``xyxy`` and
        ``with_box_format`` convert explicitly.
    confidences : Float64Array
        Confidence of each detection in ``[0, 1]``, shape (N,).
    class_indices : Int64Array
        Contiguous index of each detection's category in ``label_set``, shape (N,).
    label_set : LabelSet
        Label set the classes belong to.
    image_size : ImageSize
        Size of the image the boxes refer to.

    Raises
    ------
    ValueError
        If array lengths disagree or a class index is outside the label set.
    """

    boxes: Boxes2D
    confidences: Float64Array
    class_indices: Int64Array
    label_set: LabelSet
    image_size: ImageSize

    def __post_init__(self) -> None:
        detection_count: int = len(self.boxes)
        if self.confidences.shape != (detection_count,):
            raise ValueError(f"confidences must have shape ({detection_count},). got {self.confidences.shape}")
        if self.class_indices.shape != (detection_count,):
            raise ValueError(f"class_indices must have shape ({detection_count},). got {self.class_indices.shape}")
        class_count: int = len(self.label_set)
        if detection_count and (self.class_indices.min() < 0 or self.class_indices.max() >= class_count):
            raise ValueError(f"class_indices must be in [0, {class_count}). got {self.class_indices}")

    @classmethod
    def from_xyxy(
        cls,
        xyxy: Float64Array,
        confidences: Float64Array,
        class_indices: Int64Array,
        label_set: LabelSet,
        image_size: ImageSize,
    ) -> "DetectionResult":
        """
        Build a result from raw XYXY pixel boxes, clipped to the image.

        Boxes with zero width or height after clipping are dropped together with their confidences and classes; the
        order of the others is kept.

        Parameters
        ----------
        xyxy : Float64Array
            Absolute pixel boxes, shape (N, 4).
        confidences : Float64Array
            Confidence of each detection in ``[0, 1]``, shape (N,).
        class_indices : Int64Array
            Category index of each detection in ``label_set``, shape (N,).
        label_set : LabelSet
            Label set the classes belong to.
        image_size : ImageSize
            Size of the source image.

        Returns
        -------
        DetectionResult
            Sanitized detections.
        """
        boxes_xyxy: Float64Array = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4).copy()
        boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]].clip(0.0, float(image_size.width))
        boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]].clip(0.0, float(image_size.height))
        is_valid: BoolArray = (boxes_xyxy[:, 2] > boxes_xyxy[:, 0]) & (boxes_xyxy[:, 3] > boxes_xyxy[:, 1])
        return cls(
            boxes=Boxes2D.register(value=boxes_xyxy[is_valid], box2d_format=Box2DFormat.XYXY),
            confidences=np.asarray(confidences, dtype=np.float64)[is_valid],
            class_indices=np.asarray(class_indices, dtype=np.int64)[is_valid],
            label_set=label_set,
            image_size=image_size,
        )

    @classmethod
    def empty(
        cls, label_set: LabelSet, image_size: ImageSize, box_format: Box2DFormat = Box2DFormat.XYXY
    ) -> "DetectionResult":
        """
        Build a result without detections.

        Parameters
        ----------
        label_set : LabelSet
            Label set of the detector.
        image_size : ImageSize
            Size of the source image.
        box_format : Box2DFormat
            Format of the (empty) boxes, e.g. the one the detector's other results have.

        Returns
        -------
        DetectionResult
            Result with zero detections.
        """
        return cls(
            boxes=Boxes2D.register(value=np.zeros((0, 4), dtype=np.float64), box2d_format=box_format),
            confidences=np.zeros((0,), dtype=np.float64),
            class_indices=np.zeros((0,), dtype=np.int64),
            label_set=label_set,
            image_size=image_size,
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
    def xyxy(self) -> Float64Array:
        """
        Boxes as absolute corner coordinates, converted explicitly when they are held in another format.

        Boxes already in XYXY are returned without a copy when they are float64; any other format is converted on
        every access, an O(N) pass allocating a new array, so keep the returned array instead of reading it in a loop,
        or read ``boxes`` in its own format.

        Returns
        -------
        Float64Array
            Absolute XYXY pixel boxes, shape (N, 4).
        """
        return np.asarray(self.boxes.to_format(Box2DFormat.XYXY), dtype=np.float64).reshape(-1, 4)

    def with_box_format(self, box_format: Box2DFormat) -> "DetectionResult":
        """
        Convert the boxes of these detections to another format.

        Parameters
        ----------
        box_format : Box2DFormat
            Target format; aliases such as ``CXCYWH`` are held as their canonical format.

        Returns
        -------
        DetectionResult
            This result itself when the boxes already have that format, else a converted copy.
        """
        if box_format.standardize_format() is self.box_format.standardize_format():
            return self
        return replace(self, boxes=Boxes2D.register(value=self.boxes.to_format(box_format), box2d_format=box_format))

    @property
    def category_ids(self) -> Int64Array:
        """
        Dataset category id of each detection, e.g. for COCO result files.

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

    @property
    def categories(self) -> tuple[Category, ...]:
        """
        Category of each detection.

        Returns
        -------
        tuple[Category, ...]
            One category per detection.
        """
        categories: tuple[Category, ...] = self.label_set.categories
        indices: list[int] = self.class_indices.tolist()
        return tuple(categories[index] for index in indices)

    def __len__(self) -> int:
        return len(self.confidences)

    def __iter__(self) -> Iterator[Detection]:
        values: NumericArray = self.boxes.value
        box_format: Box2DFormat = self.box_format
        categories: tuple[Category, ...] = self.categories
        for index, category in enumerate(categories):
            yield Detection(
                box=Box2D.register(value=values[index], box2d_format=box_format),
                confidence=float(self.confidences[index]),
                category=category,
            )

    def select(self, indices: BoolArray | Int64Array) -> "DetectionResult":
        """
        Keep a subset of detections.

        Parameters
        ----------
        indices : BoolArray | Int64Array
            Boolean mask of shape (N,) or integer indices.

        Returns
        -------
        DetectionResult
            Detections at the given indices, in the given order, with boxes in the same format.
        """
        return DetectionResult(
            boxes=Boxes2D.register(value=self.boxes.value[indices].reshape(-1, 4), box2d_format=self.box_format),
            confidences=self.confidences[indices],
            class_indices=self.class_indices[indices],
            label_set=self.label_set,
            image_size=self.image_size,
        )

    def filter_by_confidence(self, confidence_threshold: float) -> "DetectionResult":
        """
        Keep detections whose confidence is at least ``confidence_threshold``.

        Parameters
        ----------
        confidence_threshold : float
            Minimum confidence to keep.

        Returns
        -------
        DetectionResult
            Filtered detections.
        """
        return self.select(self.confidences >= confidence_threshold)

    def filter_by_class_names(self, class_names: Iterable[str]) -> "DetectionResult":
        """
        Keep detections of some classes, e.g. ``("person",)`` for the input of top-down pose estimation.

        Parameters
        ----------
        class_names : Iterable[str]
            Canonical names or aliases of the classes to keep.

        Returns
        -------
        DetectionResult
            Filtered detections, in their order.

        Raises
        ------
        KeyError
            If a name matches no category of the label set.
        """
        return self.select(np.isin(self.class_indices, self.label_set.indices_of(class_names)))

    def sort_by_confidence(self) -> "DetectionResult":
        """
        Order detections by descending confidence.

        Returns
        -------
        DetectionResult
            Sorted detections.
        """
        order: Int64Array = np.argsort(-self.confidences, kind="stable").astype(np.int64)
        return self.select(order)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(detections={len(self)}, box_format={self.box_format.value!r}, "
            + f"image_size=({self.image_size.width}, {self.image_size.height}), label_set={self.label_set.name!r})"
        )
