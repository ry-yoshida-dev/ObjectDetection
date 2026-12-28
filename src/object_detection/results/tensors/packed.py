from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import override

import torch
from array_type import Int64Array
from array_utility import RowGroups
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from inference_engine import HostDownloader, HostUploader, TensorRowGroups

from ..arrays import DetectionBatch
from ..tensor import DetectionTensors


@dataclass(frozen=True, eq=False)
class PackedDetectionTensors(DetectionTensors):
    """
    Detections of many images on the device, one row each, for a second stage that works on every detection, such as a
    pose model on the crop of each person.

    This is ``DetectionBatch`` for a GPU pipeline, with the same ``rows_...`` methods and ``select``. Whatever else a
    model says about each detection is held next to these tensors with the same rows and follows by plain indexing,
    ``values[rows]``, which never makes the host wait; only finding how many rows remain does.

    Attributes
    ----------
    boxes : Boxes2D[torch.Tensor]
        Boxes of shape (M, 4).
    row_groups : TensorRowGroups
        Rows of each image, including images without detections: group ``i`` holds the detections of image ``i``.
    """

    row_groups: TensorRowGroups

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        if self.confidences.ndim != 1:
            raise ValueError(f"boxes must have shape (M, 4). got {tuple(self.boxes.value.shape)}")
        expected: tuple[int, int] = (len(self.image_sizes), len(self))
        if (self.row_groups.group_count, self.row_groups.row_count) != expected:
            raise ValueError(
                f"row_groups must divide {expected[1]} detections among {expected[0]} images. "
                + f"got {self.row_groups.row_count} among {self.row_groups.group_count}"
            )
        if self.row_groups.device != self.device:
            raise ValueError(f"row_groups must be on {self.device}. got {self.row_groups.device}")

    @classmethod
    def concatenate(cls, parts: Sequence["PackedDetectionTensors"]) -> "PackedDetectionTensors":
        """
        Join the detections of several batches into one, in order, without the host waiting.

        Parameters
        ----------
        parts : Sequence[PackedDetectionTensors]
            Batches with the same class set and device; boxes in another format than the first part's are converted to
            it.

        Returns
        -------
        PackedDetectionTensors
            The only part itself, or the images of every part with their rows.

        Raises
        ------
        ValueError
            If ``parts`` is empty or the parts disagree.
        """
        if not parts:
            raise ValueError("parts must contain at least one batch.")
        first: PackedDetectionTensors = parts[0]
        if len(parts) == 1:
            return first
        if any(part.class_set != first.class_set or part.device != first.device for part in parts[1:]):
            raise ValueError("parts must share their class set and device.")
        return cls(
            boxes=Boxes2D.concatenate([part.boxes for part in parts]),
            confidences=torch.cat([part.confidences for part in parts]),
            class_indices=torch.cat([part.class_indices for part in parts]),
            class_set=first.class_set,
            image_sizes=tuple(size for part in parts for size in part.image_sizes),
            row_groups=TensorRowGroups.concatenate([part.row_groups for part in parts]),
        )

    @property
    def image_indices(self) -> torch.Tensor:
        """
        Position of each detection's image in the batch.

        Returns
        -------
        torch.Tensor
            Non-decreasing int64 image indices, shape (M,).
        """
        return self.row_groups.group_indices

    def __len__(self) -> int:
        return int(self.confidences.shape[0])

    def rows_with_confidence(self, minimum: float) -> torch.Tensor:
        """
        Rows of the detections that are confident enough. The host waits once, for their number.

        Parameters
        ----------
        minimum : float
            Lowest confidence to keep.

        Returns
        -------
        torch.Tensor
            int64 rows for ``select``, in their order.
        """
        return (self.confidences >= minimum).nonzero().squeeze(1)

    def rows_of_classes(self, class_names: Iterable[str]) -> torch.Tensor:
        """
        Rows of the detections of some classes. The host waits once, for their number.

        Parameters
        ----------
        class_names : Iterable[str]
            Names or aliases of the classes to keep.

        Returns
        -------
        torch.Tensor
            int64 rows for ``select``, in their order.

        Raises
        ------
        KeyError
            If a name matches no class of the class set.
        """
        kept: torch.Tensor = HostUploader.tensor(self.class_set.indices_of(class_names), torch.int64, self.device)
        return torch.isin(self.class_indices, kept).nonzero().squeeze(1)

    def rows_by_confidence(self) -> torch.Tensor:
        """
        Every row, those of each image by descending confidence, without the host waiting.

        Returns
        -------
        torch.Tensor
            int64 rows for ``select``; ties keep their order.
        """
        rows, _ = self.row_groups.select(torch.argsort(self.confidences, descending=True, stable=True))
        return rows

    def rows_after_suppression(self, iou_threshold: float, *, is_class_agnostic: bool = False) -> torch.Tensor:
        """
        Rows whose box no more confident box of the same image (and class) overlaps, found for all images in one call.

        Runs on the host after one transfer, in float64 on every device, so the rows are those of ``DetectionBatch``;
        on the device, the host would have to wait for the number of rows too.

        Parameters
        ----------
        iou_threshold : float
            IoU above which the less confident box is left out, in ``[0, 1]``.
        is_class_agnostic : bool
            Whether boxes of different classes suppress each other too.

        Returns
        -------
        torch.Tensor
            int64 rows for ``select``, in their order.

        Raises
        ------
        ValueError
            If ``iou_threshold`` is outside ``[0, 1]``.
        """
        rows: Int64Array = self.to_batch().rows_after_suppression(iou_threshold, is_class_agnostic=is_class_agnostic)
        return HostUploader.tensor(rows, torch.int64, self.device)

    def select(self, rows: torch.Tensor) -> "PackedDetectionTensors":
        """
        Keep some detections without the host waiting; every image stays, possibly without detections.

        Parameters
        ----------
        rows : torch.Tensor
            int64 rows to keep, ordered by image, as a ``rows_...`` method gives them. ``row_groups.select`` orders any
            rows by image.

        Returns
        -------
        PackedDetectionTensors
            Row ``i`` is row ``rows[i]`` of these detections.

        Raises
        ------
        TypeError
            If ``rows`` is a mask, whose rows ``mask.nonzero()`` finds.
        ValueError
            If rows on the CPU are not ordered by image; on another device this is not checked and gives undefined
            groups.
        IndexError
            If a row on the CPU does not exist, negative ones included; on another device this is not checked.
        """
        if rows.dtype == torch.bool:
            raise TypeError("rows must be int64 row indices; mask.nonzero().squeeze(1) finds those of a mask.")
        if rows.device.type == "cpu" and bool((rows < 0).any()):
            raise IndexError(f"rows must be in [0, {len(self)}). got {rows[rows < 0].tolist()}")
        row_groups: TensorRowGroups = TensorRowGroups.from_group_indices(
            self.image_indices[rows], len(self.image_sizes)
        )
        return self._with_rows(rows, row_groups, self.image_sizes)

    def select_images(self, images: Sequence[int]) -> tuple[torch.Tensor, "PackedDetectionTensors"]:
        """
        Keep some images with all their detections, in the given order. The host waits once, for the number of rows.

        Parameters
        ----------
        images : Sequence[int]
            Image positions; may repeat or reorder.

        Returns
        -------
        tuple[torch.Tensor, PackedDetectionTensors]
            The int64 rows kept, with which tensors of one row per detection follow as ``values[rows]``, and the
            detections of the selected images.

        Raises
        ------
        IndexError
            If a position is outside ``range(len(self.image_sizes))``.
        """
        image_count: int = len(self.image_sizes)
        if any(not 0 <= image < image_count for image in images):
            raise IndexError(f"image indices must be in [0, {image_count}). got {list(images)}")
        rows, row_groups = self.row_groups.select_groups(HostUploader.tensor(images, torch.int64, self.device))
        return rows, self._with_rows(rows, row_groups, tuple(self.image_sizes[image] for image in images))

    def roi_boxes(self) -> torch.Tensor:
        """
        Boxes in the layout of ``torchvision.ops.roi_align`` and ``roi_pool``, to crop every detection.

        Returns
        -------
        torch.Tensor
            Rows of (image index, x1, y1, x2, y2), shape (M, 5), in the dtype of ``boxes``.
        """
        xyxy: torch.Tensor = self.boxes.to_format(Box2DFormat.XYXY)
        return torch.cat([self.image_indices.to(xyxy.dtype).unsqueeze(1), xyxy], 1)

    def to_batch(self) -> DetectionBatch:
        """
        Copy the detections to the host in one transfer.

        Returns
        -------
        DetectionBatch
            The same rows as NumPy arrays.
        """
        boxes, confidences, class_indices, offsets = HostDownloader.tensors(
            [self.boxes.value, self.confidences, self.class_indices, self.row_groups.offsets]
        )
        return DetectionBatch(
            boxes=Boxes2D(boxes.double().numpy(), self.boxes.box_format),
            confidences=confidences.double().numpy(),
            class_indices=class_indices.numpy(),
            class_set=self.class_set,
            row_groups=RowGroups(offsets.numpy()),
            image_sizes=self.image_sizes,
        )

    def _with_rows(
        self, rows: torch.Tensor, row_groups: TensorRowGroups, image_sizes: tuple[ImageSize, ...]
    ) -> "PackedDetectionTensors":
        return PackedDetectionTensors(
            boxes=self.boxes[rows],
            confidences=self.confidences[rows],
            class_indices=self.class_indices[rows],
            class_set=self.class_set,
            image_sizes=image_sizes,
            row_groups=row_groups,
        )
