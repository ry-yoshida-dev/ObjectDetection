from enum import Enum


class ColorMode(Enum):
    """
    What decides the color of each detection.

    Attributes
    ----------
    BY_CLASS : str
        The category's contiguous index, so a class keeps its color across images and checkpoints of one label set.
    BY_INSTANCE : str
        The track id when given, otherwise the detection's position in the result.
    SINGLE : str
        One color for every detection.
    """

    BY_CLASS = "by_class"
    BY_INSTANCE = "by_instance"
    SINGLE = "single"
