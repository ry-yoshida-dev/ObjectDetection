from enum import StrEnum


class RtmdetOutputName(StrEnum):
    """
    Outputs of a detection model mmdeploy exported.

    Attributes
    ----------
    DETS : str
        Boxes in input pixels and their scores, (x1, y1, x2, y2, score), shape (B, N, 5).
    LABELS : str
        Class index of each box, shape (B, N).
    """

    DETS = "dets"
    LABELS = "labels"
