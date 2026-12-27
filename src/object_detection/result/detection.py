from dataclasses import dataclass

from geometry import Box2D


@dataclass(frozen=True)
class Detection:
    """
    One detected object, for code that handles objects one by one, given by iterating a ``DetectionResult``.

    Attributes
    ----------
    box : Box2D
        Bounding box in absolute pixel coordinates, in the format of the result it came from (``box.box_format``).
    confidence : float
        Confidence in ``[0, 1]``.
    class_index : int
        Class index, comparable with the dataset's enum: ``detection.class_index == Coco80Class.PERSON``.
    class_name : str
        Name of the class.
    category_id : int
        Id the dataset's annotation files give the class; for COCO, a ``Coco90Class`` value.
    """

    box: Box2D
    confidence: float
    class_index: int
    class_name: str
    category_id: int
