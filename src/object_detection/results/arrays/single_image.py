from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self, override

import numpy as np
from array_type import Float64Array, Int64Array
from geometry import Boxes2D

from ..array import DetectionRows
from ..detection import Detection

if TYPE_CHECKING:
    # image_tools loads PyTorch, which these results do without.
    from image_tools import ImageSize


@dataclass(frozen=True, eq=False)
class DetectionResult(DetectionRows):
    """
    Detections of one image, for applications that show or store images one by one, given by ``ObjectDetector.detect``
    and by indexing a ``DetectionBatch``, whose arrays it views.

    Results of all models trained on one dataset, e.g. COCO, share class indices and category ids, so they
    compare and merge directly. Iterating gives each ``Detection``.

    Attributes
    ----------
    image_size : ImageSize
        Size of the image the boxes refer to.
    """

    image_size: ImageSize

    @property
    @override
    def image_indices(self) -> Int64Array:
        """
        Position of each detection's image, the only one.

        Returns
        -------
        Int64Array
            Zeros, shape (N,).
        """
        return np.zeros(len(self), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.confidences)

    def __iter__(self) -> Iterator[Detection]:
        class_names: tuple[str, ...] = self.class_names
        category_ids: Int64Array = self.category_ids
        for row, class_name in enumerate(class_names):
            yield Detection(
                box=self.boxes[row],
                confidence=float(self.confidences[row]),
                class_index=int(self.class_indices[row]),
                class_name=class_name,
                category_id=int(category_ids[row]),
            )

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(detections={len(self)}, box_format={self.boxes.box_format.value!r}, "
            + f"image_size=({self.image_size.width}, {self.image_size.height}), class_set={self.class_set})"
        )

    @override
    def _with_rows(
        self,
        boxes: Boxes2D[Float64Array],
        confidences: Float64Array,
        class_indices: Int64Array,
        image_indices: Int64Array,
    ) -> Self:
        return replace(self, boxes=boxes, confidences=confidences, class_indices=class_indices)
