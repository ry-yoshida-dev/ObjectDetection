from enum import Enum

import numpy as np
from array_type import Float64Array, Int64Array


class DrawOrder(Enum):
    """
    Order detections are drawn in; later ones cover earlier ones.

    Attributes
    ----------
    LARGEST_FIRST : str
        By descending box area, so small boxes inside large ones stay visible.
    LEAST_CONFIDENT_FIRST : str
        By ascending confidence, so the most confident detections end on top.
    INPUT : str
        In the order of the result.
    """

    LARGEST_FIRST = "largest_first"
    LEAST_CONFIDENT_FIRST = "least_confident_first"
    INPUT = "input"

    def order(self, areas: Float64Array, confidences: Float64Array) -> Int64Array:
        """
        Sort the detections into drawing order.

        Parameters
        ----------
        areas : Float64Array
            Box area of each detection, shape (N,).
        confidences : Float64Array
            Confidence of each detection, shape (N,).

        Returns
        -------
        Int64Array
            Permutation of ``range(N)``; ties keep the order of the result.
        """
        match self:
            case DrawOrder.LARGEST_FIRST:
                return np.argsort(-areas, kind="stable").astype(np.int64)
            case DrawOrder.LEAST_CONFIDENT_FIRST:
                return np.argsort(confidences, kind="stable").astype(np.int64)
            case DrawOrder.INPUT:
                return np.arange(len(areas), dtype=np.int64)
