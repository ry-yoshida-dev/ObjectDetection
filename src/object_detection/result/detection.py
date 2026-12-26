from dataclasses import dataclass

from geometry import Box2D

from ..labels import Category


@dataclass(frozen=True)
class Detection:
    """
    Single detected object.

    Attributes
    ----------
    box : Box2D
        Bounding box in absolute pixel coordinates, in the format of the result it came from (``box.box_format``).
    confidence : float
        Confidence in ``[0, 1]``.
    category : Category
        Class of the object in the detector's label set: label set name, contiguous index, dataset category id and
        canonical name.
    """

    box: Box2D
    confidence: float
    category: Category

    @property
    def class_name(self) -> str:
        """
        Canonical name of the class.

        Returns
        -------
        str
            ``category.name``.
        """
        return self.category.name
