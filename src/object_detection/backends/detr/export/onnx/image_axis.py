from enum import IntEnum


class DetrImageAxis(IntEnum):
    """
    Axes of the image input whose length an exported model may leave open, by position in ``(B, 3, H, W)``.

    ``DetrOnnxSource`` names each after its member; every model has an open batch size, and those of checkpoints keeping
    the aspect ratio also open height and width.
    """

    BATCH = 0
    HEIGHT = 2
    WIDTH = 3
