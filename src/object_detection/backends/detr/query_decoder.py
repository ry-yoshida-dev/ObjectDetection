from collections.abc import Sequence
from typing import ClassVar

import torch
from array_type import Int64Array
from geometry import Box2DFormat
from torchvision.ops import batched_nms

from ...labels import CheckpointLabelMap
from ...options import PostProcessing
from ...result import DetectionResult, ImageSize
from ...tensor_result import DetectionTensors
from .class_scoring import ClassScoring


class QueryDecoder:
    """
    Turns the logits and boxes of every query into detections in the categories of a label set.

    Only the columns of the requested categories are ranked, so placeholder columns (``"N/A"``, ``"None"``) never yield
    a detection and a class filter costs no extra ranking. Everything runs on the device of the outputs with fixed
    shapes, so ranking, thresholding, box scaling and clipping never make the host wait for the device; the rows that
    fail a step are marked invalid instead of dropped. Suppression, when enabled, runs once for the whole batch and
    synchronizes, since the number of boxes it keeps is data-dependent.

    Boxes come out as absolute XYXY pixels: the models predict normalized (cx, cy, w, h), and corners are what clipping
    and suppression need, so the one conversion is the one the ``transformers`` reference post-processing does too.
    """

    BOX_FORMAT: ClassVar[Box2DFormat] = Box2DFormat.XYXY

    def __init__(self, scoring: ClassScoring, label_map: CheckpointLabelMap) -> None:
        """
        Parameters
        ----------
        scoring : ClassScoring
            How the classifier scores classes.
        label_map : CheckpointLabelMap
            Category of every classifier column.
        """
        self._scoring: ClassScoring = scoring
        self._label_map: CheckpointLabelMap = label_map
        self._columns: dict[tuple[tuple[int, ...] | None, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self._scale: tuple[tuple[ImageSize, ...], torch.device, torch.Tensor] | None = None

    @property
    def logit_count(self) -> int:
        """
        Number of logits the classifier must output per query.

        Returns
        -------
        int
            Columns of ``id2label`` plus the no-object column, if any.
        """
        return self._label_map.column_count + self._scoring.extra_column_count()

    def decode(
        self,
        logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> list[DetectionResult]:
        """
        Decode the outputs of one forward pass into results on the host.

        Parameters
        ----------
        logits : torch.Tensor
            Classifier logits, shape (B, Q, ``logit_count``).
        pred_boxes : torch.Tensor
            Boxes as (cx, cy, w, h) relative to each image, shape (B, Q, 4).
        image_sizes : Sequence[ImageSize]
            Size of each image.
        post_processing : PostProcessing
            Number of detections, threshold and suppression.
        class_indices : Int64Array | None
            Label set indices of the classes to detect; None for every class.

        Returns
        -------
        list[DetectionResult]
            One result per image, ordered by descending confidence, with XYXY boxes clipped to the image.

        Raises
        ------
        ValueError
            If the shapes disagree with each other, the image sizes or the label map.
        """
        return self.decode_tensors(logits, pred_boxes, image_sizes, post_processing, class_indices).to_results()

    def decode_tensors(
        self,
        logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> DetectionTensors:
        """
        Decode the outputs of one forward pass, keeping the detections on the device of the outputs.

        Parameters
        ----------
        logits : torch.Tensor
            Classifier logits, shape (B, Q, ``logit_count``).
        pred_boxes : torch.Tensor
            Boxes as (cx, cy, w, h) relative to each image, shape (B, Q, 4).
        image_sizes : Sequence[ImageSize]
            Size of each image.
        post_processing : PostProcessing
            Number of detections, threshold and suppression.
        class_indices : Int64Array | None
            Label set indices of the classes to detect; None for every class.

        Returns
        -------
        DetectionTensors
            The ``min(max_detections, candidates)`` best rows of every image, by descending confidence, with XYXY
            boxes clipped to the image; rows below the threshold, suppressed or empty after clipping are invalid.

        Raises
        ------
        ValueError
            If the shapes disagree with each other, the image sizes or the label map.
        """
        batch_size: int = logits.shape[0]
        if logits.ndim != 3 or logits.shape[2] != self.logit_count:
            raise ValueError(f"logits must have shape (B, Q, {self.logit_count}). got {tuple(logits.shape)}")
        if pred_boxes.shape != (*logits.shape[:2], 4):
            raise ValueError(f"pred_boxes must have shape {(*logits.shape[:2], 4)}. got {tuple(pred_boxes.shape)}")
        if len(image_sizes) != batch_size:
            raise ValueError(f"expected {batch_size} image sizes. got {len(image_sizes)}")
        device: torch.device = logits.device
        columns, candidate_classes = self._column_tensors(class_indices, device)
        confidences: torch.Tensor = self._scoring.confidences(logits).index_select(2, columns)
        top_confidences, query_indices, positions = self._scoring.rank(confidences, post_processing.max_detections)
        selected: torch.Tensor = pred_boxes.float().gather(1, query_indices.unsqueeze(-1).expand(-1, -1, 4))
        scale: torch.Tensor = self._scale_of(tuple(image_sizes), device)
        centers, sizes = selected[..., :2], selected[..., 2:]
        xyxy: torch.Tensor = torch.cat([centers - 0.5 * sizes, centers + 0.5 * sizes], dim=-1) * scale
        classes: torch.Tensor = candidate_classes[positions]
        is_valid: torch.Tensor = top_confidences >= post_processing.confidence_threshold
        iou_threshold: float | None = post_processing.nms_iou_threshold
        if iou_threshold is not None:
            is_valid = is_valid & self._kept_by_suppression(
                xyxy, top_confidences, classes, iou_threshold, post_processing.is_class_agnostic_nms
            )
        # Suppression compares the boxes as predicted, as the per-image reference does, so clipping comes after it.
        clipped: torch.Tensor = torch.minimum(xyxy.clamp(min=0.0), scale)
        is_valid = is_valid & (clipped[..., 2] > clipped[..., 0]) & (clipped[..., 3] > clipped[..., 1])
        return DetectionTensors(
            boxes=clipped,
            box_format=self.BOX_FORMAT,
            confidences=top_confidences,
            class_indices=classes,
            is_valid=is_valid,
            image_sizes=tuple(image_sizes),
            label_set=self._label_map.label_set,
        )

    def _kept_by_suppression(
        self,
        xyxy: torch.Tensor,
        confidences: torch.Tensor,
        classes: torch.Tensor,
        iou_threshold: float,
        is_class_agnostic: bool,
    ) -> torch.Tensor:
        # One call for the whole batch: each image (and, class-wise, each class) is its own group. Rows below the
        # threshold join it harmlessly, as only a more confident box suppresses another and every one of them is less
        # confident than every row above the threshold.
        batch_size, row_count = confidences.shape
        image_indices: torch.Tensor = torch.arange(batch_size, device=xyxy.device).repeat_interleave(row_count)
        groups: torch.Tensor = (
            image_indices if is_class_agnostic else image_indices * len(self._label_map.label_set) + classes.flatten()
        )
        kept: torch.Tensor = batched_nms(xyxy.reshape(-1, 4), confidences.flatten(), groups, iou_threshold)
        is_kept: torch.Tensor = torch.zeros(batch_size * row_count, dtype=torch.bool, device=xyxy.device)
        return is_kept.index_fill_(0, kept, True).view(batch_size, row_count)

    def _column_tensors(
        self, class_indices: Int64Array | None, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key: tuple[int, ...] | None = None if class_indices is None else tuple(sorted(set(class_indices.tolist())))
        if (key, device) not in self._columns:
            columns: Int64Array = self._label_map.columns_of(class_indices)
            self._columns[(key, device)] = (
                torch.from_numpy(columns).to(device),
                torch.from_numpy(self._label_map.column_indices[columns]).to(device),
            )
        return self._columns[(key, device)]

    def _scale_of(self, image_sizes: tuple[ImageSize, ...], device: torch.device) -> torch.Tensor:
        # Video frames share one size, so the last scale is reused instead of copied to the device again.
        if self._scale is None or self._scale[0] != image_sizes or self._scale[1] != device:
            values: torch.Tensor = torch.tensor(
                [[size.width, size.height, size.width, size.height] for size in image_sizes], dtype=torch.float32
            )
            self._scale = (image_sizes, device, values.to(device, non_blocking=True).unsqueeze(1))
        return self._scale[2]
