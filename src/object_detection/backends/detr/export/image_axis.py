from enum import IntEnum


class DetrImageAxis(IntEnum):
    """
    Axes of the image input whose length an exported graph may leave open, by position in ``(B, 3, H, W)``.

    ``DetrExporter`` names each after its member; every graph has an open batch size, and those of checkpoints keeping
    the aspect ratio also open height and width.
    """

    BATCH = 0
    HEIGHT = 2
    WIDTH = 3
