from dataclasses import dataclass, replace

import torch
from array_type import Int64Array
from geometry import Boxes2D
from inference_engine import HostUploader

from ..results.tensors import PackedDetectionTensors, PaddedDetectionTensors
from ..settings.post_processing import PostProcessing


@dataclass(frozen=True, kw_only=True)
class DetectionSelector:
    """
    Chooses the detections among the boxes a network predicts.

    Every step but the suppression runs on the device of the boxes. Boxes compete as the network predicts them, reaching
    over the edge of the image or not; those wholly outside take no part, so they neither remove a visible box nor count
    towards ``max_detections``.

    Attributes
    ----------
    nms_iou_threshold : float | None
        IoU above which the less confident of two boxes is removed, in ``[0, 1]``; None removes none, for networks that
        do so themselves.
    is_nms_class_agnostic : bool
        Whether boxes of different classes remove each other too.

    Raises
    ------
    ValueError
        If ``nms_iou_threshold`` is outside ``[0, 1]``.
    """

    nms_iou_threshold: float | None = None
    is_nms_class_agnostic: bool = False

    def __post_init__(self) -> None:
        if self.nms_iou_threshold is not None and not 0.0 <= self.nms_iou_threshold <= 1.0:
            raise ValueError(f"nms_iou_threshold must be in [0, 1]. got {self.nms_iou_threshold}")

    def select(
        self, candidates: PaddedDetectionTensors, post_processing: PostProcessing, class_indices: Int64Array | None
    ) -> PaddedDetectionTensors:
        """
        Keep the best candidates of each image. The host waits for their number, and once more to suppress.

        Parameters
        ----------
        candidates : PaddedDetectionTensors
            Boxes in image pixels, in any order; those marked invalid or outside the image are left out.
        post_processing : PostProcessing
            Confidence threshold and number of detections.
        class_indices : Int64Array | None
            Classes to detect; None for every class.

        Returns
        -------
        PaddedDetectionTensors
            ``post_processing.max_detections`` rows per image, or as many as there are candidates when these are fewer,
            by descending confidence, clipped to the image.
        """
        device: torch.device = candidates.device
        is_kept: torch.Tensor = (
            candidates.is_valid
            & (candidates.confidences >= post_processing.confidence_threshold)
            & candidates.boxes.is_valid()
            & self._clipped(candidates).is_valid()
        )
        if class_indices is not None:
            is_kept &= torch.isin(candidates.class_indices, HostUploader.tensor(class_indices, torch.int64, device))
        kept: PaddedDetectionTensors = replace(candidates, is_valid=is_kept)
        detections: PackedDetectionTensors = kept.pack(kept.valid_rows())
        if self.nms_iou_threshold is not None:
            detections = detections.select(
                detections.rows_after_suppression(self.nms_iou_threshold, is_class_agnostic=self.is_nms_class_agnostic)
            )
        ranked: PackedDetectionTensors = detections.select(detections.rows_by_confidence())
        rows_per_image: int = max(1, min(post_processing.max_detections, candidates.is_valid.shape[1]))
        best: PaddedDetectionTensors = PaddedDetectionTensors.from_packed(ranked, rows_per_image)
        return replace(best, boxes=self._clipped(best))

    @staticmethod
    def _clipped(detections: PaddedDetectionTensors) -> Boxes2D[torch.Tensor]:
        sides: torch.Tensor = HostUploader.tensor(
            [[size.width, size.height] for size in detections.image_sizes], torch.float32, detections.device
        )
        return detections.boxes.clipped(sides[:, :1], sides[:, 1:])
