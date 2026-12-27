from enum import Enum


class ColorMode(Enum):
    """
    What decides the color of each detection.

    Attributes
    ----------
    BY_CLASS : str
        The class index, so a class keeps its color across images and checkpoints of one label set.
    BY_INSTANCE : str
        The detection's position in the result.
    SINGLE : str
        One color for every detection.
    """

    BY_CLASS = "by_class"
    BY_INSTANCE = "by_instance"
    SINGLE = "single"
