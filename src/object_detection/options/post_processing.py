import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PostProcessing:
    """
    How the scored queries of a detector become detections.

    The classes are restricted before ranking, so ``max_detections`` counts only detections of ``class_names``, and a
    single-class detector (e.g. people for top-down pose estimation) ranks that class's scores alone.

    Attributes
    ----------
    confidence_threshold : float
        Minimum confidence of a detection, in ``[0, 1]``.
    max_detections : int
        Most detections per image, taken by descending confidence before the threshold, as DETR evaluation does.
    class_names : tuple[str, ...]
        Classes to detect, by canonical name or alias of the detector's label set; empty detects every class.
    nms_iou_threshold : float | None
        IoU above which a less confident box is removed by non-maximum suppression; None skips it, as DETR-style
        detectors need no suppression.
    is_class_agnostic_nms : bool
        Whether suppression compares boxes of different classes too, so one object keeps one class.

    Raises
    ------
    ValueError
        If a threshold is outside ``[0, 1]``, ``max_detections`` is not positive, or ``class_names`` repeats a name.
    """

    confidence_threshold: float = 0.5
    max_detections: int = 100
    class_names: tuple[str, ...] = ()
    nms_iou_threshold: float | None = None
    is_class_agnostic_nms: bool = False

    def __post_init__(self) -> None:
        if not (math.isfinite(self.confidence_threshold) and 0.0 <= self.confidence_threshold <= 1.0):
            raise ValueError(f"confidence_threshold must be in [0, 1]. got {self.confidence_threshold}")
        if self.max_detections <= 0:
            raise ValueError(f"max_detections must be positive. got {self.max_detections}")
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError(f"class_names must not repeat a name. got {self.class_names}")
        if self.nms_iou_threshold is not None and not (
            math.isfinite(self.nms_iou_threshold) and 0.0 <= self.nms_iou_threshold <= 1.0
        ):
            raise ValueError(f"nms_iou_threshold must be in [0, 1]. got {self.nms_iou_threshold}")
