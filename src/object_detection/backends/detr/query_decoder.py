from collections.abc import Sequence

import torch
from array_type import Int64Array
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from inference_engine import HostUploader

from ...results.tensors import PaddedDetectionTensors
from ...settings.post_processing import PostProcessing
from .label_columns import DetrLabelColumns


class DetrQueryDecoder:
    """
    Turns the logits and boxes a DETR-style model gives per query into detections in the classes of a class set, for
    ``DetrDetector``.

    Classes scored by a sigmoid each are ranked as (query, class) pairs, so one query may yield boxes of several
    classes; with a softmax over the classes and a trailing no-object class, a query yields its most confident class.
    Both are the reference post-processing of their models.

    Only the columns of the requested classes are ranked, so placeholder columns (``"N/A"``, ``"None"``) never yield
    a detection and a class filter costs no extra ranking. Everything runs on the device of the outputs with fixed
    shapes, so ranking, thresholding, box scaling and clipping never make the host wait for the device; the rows that
    fail a step are marked invalid instead of dropped.

    Boxes come out as absolute XYXY pixels: the models predict normalized (cx, cy, w, h), and corners are what clipping
    needs, so the one conversion is the one the ``transformers`` reference post-processing does too.
    """

    def __init__(self, label_columns: DetrLabelColumns, *, is_softmax_scored: bool) -> None:
        """
        Parameters
        ----------
        label_columns : DetrLabelColumns
            Class of every classifier column.
        is_softmax_scored : bool
            Whether the classifier has a no-object class and is scored by softmax, not by a sigmoid per class.
        """
        self._label_columns: DetrLabelColumns = label_columns
        self._is_softmax_scored: bool = is_softmax_scored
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
        return self._label_columns.column_count + int(self._is_softmax_scored)

    def decode(
        self,
        logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> PaddedDetectionTensors:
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
            Number of detections and threshold.
        class_indices : Int64Array | None
            Class set indices of the classes to detect; None for every class.

        Returns
        -------
        PaddedDetectionTensors
            The ``K = min(max_detections, candidates)`` best rows of every image, by descending confidence, with XYXY
            boxes clipped to the image; rows below the threshold or empty after clipping are invalid.

        Raises
        ------
        ValueError
            If the shapes disagree with each other, the image sizes or the label columns.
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
        scores: torch.Tensor = logits.float().softmax(-1) if self._is_softmax_scored else logits.float().sigmoid()
        # topk ranks NaN first, so a query that overflowed would take the places of real detections.
        top_confidences, query_indices, positions = self._rank(
            scores.index_select(2, columns).nan_to_num(nan=-1.0), post_processing.max_detections
        )
        selected: torch.Tensor = pred_boxes.float().gather(1, query_indices.unsqueeze(-1).expand(-1, -1, 4))
        scale: torch.Tensor = self._scale_of(tuple(image_sizes), device)
        xyxy: torch.Tensor = Boxes2D(selected, Box2DFormat.CXCYWH).to_format(Box2DFormat.XYXY) * scale
        boxes: Boxes2D[torch.Tensor] = Boxes2D(xyxy, Box2DFormat.XYXY).clipped(scale[..., 0], scale[..., 1])
        return PaddedDetectionTensors(
            boxes=boxes,
            confidences=top_confidences,
            class_indices=candidate_classes[positions],
            class_set=self._label_columns.class_set,
            image_sizes=tuple(image_sizes),
            is_valid=(top_confidences >= post_processing.confidence_threshold) & boxes.is_valid(),
        )

    def _rank(self, confidences: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Take at most ``count`` detections of every image from confidences of shape (B, Q, M): their confidences,
        queries and positions among the M classes, by descending confidence.
        """
        _, query_count, class_count = confidences.shape
        if self._is_softmax_scored:
            best_confidences, best_positions = confidences.max(dim=-1)
            top_confidences, query_indices = best_confidences.topk(min(count, query_count))
            return top_confidences, query_indices, best_positions.gather(1, query_indices)
        top_confidences, flat_indices = confidences.flatten(1).topk(min(count, query_count * class_count))
        return top_confidences, flat_indices // class_count, flat_indices % class_count

    def _column_tensors(
        self, class_indices: Int64Array | None, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key: tuple[int, ...] | None = None if class_indices is None else tuple(sorted(set(class_indices.tolist())))
        if (key, device) not in self._columns:
            columns: Int64Array = self._label_columns.columns_of(class_indices)
            self._columns[(key, device)] = (
                HostUploader.tensor(columns, torch.int64, device),
                HostUploader.tensor(self._label_columns.column_indices[columns], torch.int64, device),
            )
        return self._columns[(key, device)]

    def _scale_of(self, image_sizes: tuple[ImageSize, ...], device: torch.device) -> torch.Tensor:
        # Video frames share one size, so the last scale is reused instead of copied to the device again. The attribute
        # is read once, since another thread may replace it with the scale of its own images at any time.
        last: tuple[tuple[ImageSize, ...], torch.device, torch.Tensor] | None = self._scale
        if last is not None and last[0] == image_sizes and last[1] == device:
            return last[2]
        values: list[list[int]] = [[size.width, size.height, size.width, size.height] for size in image_sizes]
        scale: torch.Tensor = HostUploader.tensor(values, torch.float32, device).unsqueeze(1)
        self._scale = (image_sizes, device, scale)
        return scale
