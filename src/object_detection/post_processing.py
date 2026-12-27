import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PostProcessing:
    """
    Which of the scored boxes of a model become detections, for every backend; set in the settings or per call.

    The classes are restricted first, so ``max_detections`` counts only detections of ``class_names``. What only one
    backend does, such as non-maximum suppression, belongs to its parameters.

    Attributes
    ----------
    confidence_threshold : float
        Minimum confidence of a detection, in ``[0, 1]``.
    max_detections : int
        Most detections per image, the most confident ones.
    class_names : tuple[str, ...]
        Classes to detect, by name or alias of the detector's class set; empty detects every class.

    Raises
    ------
    ValueError
        If ``confidence_threshold`` is outside ``[0, 1]``, ``max_detections`` is not positive, or
        ``class_names`` repeats a name.
    """

    confidence_threshold: float = 0.5
    max_detections: int = 100
    class_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not (math.isfinite(self.confidence_threshold) and 0.0 <= self.confidence_threshold <= 1.0):
            raise ValueError(f"confidence_threshold must be in [0, 1]. got {self.confidence_threshold}")
        if self.max_detections <= 0:
            raise ValueError(f"max_detections must be positive. got {self.max_detections}")
        if len(set(self.class_names)) != len(self.class_names):
            raise ValueError(f"class_names must not repeat a name. got {self.class_names}")
