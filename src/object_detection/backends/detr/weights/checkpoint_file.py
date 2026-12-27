from enum import StrEnum


class DetrCheckpointFile(StrEnum):
    """
    Files of a published DETR checkpoint, by their path in its repository: those ``from_pretrained`` reads.

    Attributes
    ----------
    WEIGHTS : str
        The weights.
    CONFIG : str
        Architecture and labels.
    PROCESSOR : str
        Resizing and normalization of images.
    """

    WEIGHTS = "model.safetensors"
    CONFIG = "config.json"
    PROCESSOR = "preprocessor_config.json"
