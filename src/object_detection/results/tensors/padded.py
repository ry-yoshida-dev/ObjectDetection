from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import override

import torch
from array_type import BoolArray
from array_utility import RowGroups
from geometry import Boxes2D
from image_tools import ImageSize
from inference_engine import HostDownloader, HostUploader, TensorRowGroups

from ..arrays import DetectionBatch
from ..tensor import DetectionTensors
from .packed import PackedDetectionTensors


@dataclass(frozen=True, eq=False)
class PaddedDetectionTensors(DetectionTensors):
    """
    Ranked candidates of every image on the device, the output of ``ObjectDetector.detect_tensors`` for GPU pipelines.

    Every image has the same number ``K`` of rows by descending confidence, and ``is_valid`` tells which of them are
    detections: those passing the confidence threshold and not empty after clipping to the image. Keeping the shape
    fixed instead of dropping rows is what lets ranking and thresholding run without the host waiting for the device.
    ``pack`` keeps only the detections, on the device; ``to_batch`` copies them to the host.

    Whatever else a model says about each candidate, such as an embedding, is held next to these tensors with shape
    (B, K, ...) and follows by plain indexing: ``values[images]`` for ``select_images(images)``, and
    ``values.flatten(0, 1)[rows]`` for ``pack(rows)``.

    Attributes
    ----------
    boxes : Boxes2D[torch.Tensor]
        Boxes of shape (B, K, 4).
    is_valid : torch.Tensor
        Whether each row is a detection, bool, shape (B, K).
    """

    is_valid: torch.Tensor

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        self._require("is_valid", self.is_valid, torch.bool)
        if self.is_valid.ndim != 2:
            raise ValueError(f"boxes must have shape (B, K, 4). got {tuple(self.boxes.value.shape)}")
        if len(self.image_sizes) != self.is_valid.shape[0]:
            raise ValueError(f"expected {self.is_valid.shape[0]} image sizes. got {len(self.image_sizes)}")

    @classmethod
    def from_packed(cls, detections: PackedDetectionTensors, rows_per_image: int) -> "PaddedDetectionTensors":
        """
        Give every image the same number of rows, without the host waiting.

        Parameters
        ----------
        detections : PackedDetectionTensors
            Detections, those of each image by descending confidence as ``rows_by_confidence`` orders them.
        rows_per_image : int
            Rows of each image; further detections of an image are left out, and missing ones are zeros marked invalid.

        Returns
        -------
        PaddedDetectionTensors
            Tensors of shape (B, ``rows_per_image``).

        Raises
        ------
        ValueError
            If ``rows_per_image`` is not positive.
        """
        if rows_per_image <= 0:
            raise ValueError(f"rows_per_image must be positive. got {rows_per_image}")
        image_count: int = len(detections.image_sizes)
        images: torch.Tensor = detections.image_indices
        rows: torch.Tensor = torch.arange(len(detections), device=detections.device)
        # Detections beyond rows_per_image share one more column, which is cut off again.
        columns: torch.Tensor = (rows - detections.row_groups.offsets[images]).clamp(max=rows_per_image)

        def padded(values: torch.Tensor) -> torch.Tensor:
            target: torch.Tensor = values.new_zeros((image_count, rows_per_image + 1, *values.shape[1:]))
            target[images, columns] = values
            return target[:, :rows_per_image]

        return cls(
            boxes=Boxes2D(padded(detections.boxes.value), detections.boxes.box_format),
            confidences=padded(detections.confidences),
            class_indices=padded(detections.class_indices),
            class_set=detections.class_set,
            image_sizes=detections.image_sizes,
            is_valid=padded(torch.ones_like(detections.class_indices, dtype=torch.bool)),
        )

    @classmethod
    def concatenate(cls, parts: Sequence["PaddedDetectionTensors"]) -> "PaddedDetectionTensors":
        """
        Join the detections of several batches into one, in order, without the host waiting.

        Parameters
        ----------
        parts : Sequence[PaddedDetectionTensors]
            Batches with the same class set and device; boxes in another format than the first part's are converted to
            it, and images of parts with fewer rows than another part get further rows, zeros marked invalid.

        Returns
        -------
        PaddedDetectionTensors
            The only part itself, or the parts joined along the image axis.

        Raises
        ------
        ValueError
            If ``parts`` is empty or the parts disagree.
        """
        if not parts:
            raise ValueError("parts must contain at least one batch.")
        first: PaddedDetectionTensors = parts[0]
        if len(parts) == 1:
            return first
        for part in parts[1:]:
            if part.class_set != first.class_set or part.device != first.device:
                raise ValueError("parts must share their class set and device.")
        rows_per_image: int = max(part.is_valid.shape[1] for part in parts)

        def widened(values: torch.Tensor) -> torch.Tensor:
            missing: int = rows_per_image - values.shape[1]
            if not missing:
                return values
            return torch.cat((values, values.new_zeros((values.shape[0], missing, *values.shape[2:]))), 1)

        return cls(
            boxes=Boxes2D.concatenate([Boxes2D(widened(part.boxes.value), part.boxes.box_format) for part in parts]),
            confidences=torch.cat([widened(part.confidences) for part in parts]),
            class_indices=torch.cat([widened(part.class_indices) for part in parts]),
            class_set=first.class_set,
            image_sizes=tuple(size for part in parts for size in part.image_sizes),
            is_valid=torch.cat([widened(part.is_valid) for part in parts]),
        )

    def __len__(self) -> int:
        return len(self.image_sizes)

    def to(self, device: torch.device | str) -> "PaddedDetectionTensors":
        """
        Move the detections to another device; only a move to the CPU makes the host wait.

        Parameters
        ----------
        device : torch.device | str
            Target device.

        Returns
        -------
        PaddedDetectionTensors
            This instance when already on ``device``, else a copy there.
        """
        target: torch.device = torch.device(device)
        boxes: torch.Tensor = HostUploader.move(self.boxes.value, target)
        # Not told by comparing devices: ``cuda`` and ``cuda:0`` differ, and so do ``mps`` and ``mps:0``.
        if boxes is self.boxes.value:
            return self
        return replace(
            self,
            boxes=Boxes2D(boxes, self.boxes.box_format),
            confidences=HostUploader.move(self.confidences, target),
            class_indices=HostUploader.move(self.class_indices, target),
            is_valid=HostUploader.move(self.is_valid, target),
        )

    def select_images(self, images: Sequence[int]) -> "PaddedDetectionTensors":
        """
        Keep the candidates of some images, in the given order, without the host waiting.

        Parameters
        ----------
        images : Sequence[int]
            Positions of the images to keep; may repeat or reorder.

        Returns
        -------
        PaddedDetectionTensors
            This instance when ``images`` lists every image in order, else the selected images.

        Raises
        ------
        IndexError
            If a position is outside ``range(len(self))``.
        """
        if any(not 0 <= image < len(self) for image in images):
            raise IndexError(f"image indices must be in [0, {len(self)}). got {list(images)}")
        if list(images) == list(range(len(self))):
            return self
        positions: torch.Tensor = HostUploader.tensor(images, torch.int64, self.device)
        image_sizes: tuple[ImageSize, ...] = tuple(self.image_sizes[image] for image in images)
        return replace(
            self,
            boxes=self.boxes[positions],
            confidences=self.confidences[positions],
            class_indices=self.class_indices[positions],
            is_valid=self.is_valid[positions],
            image_sizes=image_sizes,
        )

    def valid_rows(self) -> torch.Tensor:
        """
        Rows of the detections among the candidates of all images, for ``pack``.

        The host waits for the device once, since the number of detections decides the shape.

        Returns
        -------
        torch.Tensor
            int64 rows of the flattened (B * K) candidates, shape (M,), ascending: row ``r`` is candidate ``r % K`` of
            image ``r // K``.
        """
        return self.is_valid.flatten().nonzero().squeeze(1)

    def pack(self, rows: torch.Tensor) -> PackedDetectionTensors:
        """
        Keep some candidates, one row each and without padding, on the device and without the host waiting.

        Parameters
        ----------
        rows : torch.Tensor
            int64 rows of the flattened candidates, ordered by image, as ``valid_rows`` gives them.

        Returns
        -------
        PackedDetectionTensors
            Row ``i`` is candidate ``rows[i]``.

        Raises
        ------
        TypeError
            If ``rows`` is a mask, whose rows ``mask.flatten().nonzero()`` finds.
        ValueError
            If rows on the CPU are not ordered by image; on another device this is not checked and gives undefined
            groups.
        IndexError
            If a row on the CPU does not exist, negative ones included; on another device this is not checked.
        """
        self._check_rows(rows, self.is_valid.numel())
        return PackedDetectionTensors(
            boxes=Boxes2D(self.boxes.value.flatten(0, 1)[rows], self.boxes.box_format),
            confidences=self.confidences.flatten()[rows],
            class_indices=self.class_indices.flatten()[rows],
            class_set=self.class_set,
            image_sizes=self.image_sizes,
            row_groups=TensorRowGroups.from_group_indices(rows // self.is_valid.shape[1], len(self)),
        )

    def to_batch(self) -> DetectionBatch:
        """
        Copy the candidates to the host in one transfer and pack the detections among them.

        Returns
        -------
        DetectionBatch
            Detections of every image, in the order of ``valid_rows``.
        """
        boxes, confidences, class_indices, is_valid = HostDownloader.tensors(
            [self.boxes.value, self.confidences, self.class_indices, self.is_valid]
        )
        is_kept: BoolArray = is_valid.numpy()
        return DetectionBatch(
            boxes=Boxes2D(boxes.double().numpy()[is_kept], self.boxes.box_format),
            confidences=confidences.double().numpy()[is_kept],
            class_indices=class_indices.numpy()[is_kept],
            class_set=self.class_set,
            row_groups=RowGroups.from_counts(is_kept.sum(axis=1)),
            image_sizes=self.image_sizes,
        )
