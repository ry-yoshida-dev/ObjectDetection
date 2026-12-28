"""Results of a detector: NumPy arrays on the host in ``arrays``, torch tensors on the device in ``tensors``."""

from .array import DetectionRows
from .arrays import DetectionBatch, DetectionResult
from .detection import Detection

__all__ = ["DetectionRows", "Detection", "DetectionBatch", "DetectionResult"]
