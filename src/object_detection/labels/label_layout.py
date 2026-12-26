from enum import StrEnum


class LabelLayout(StrEnum):
    """
    How the output columns of a checkpoint's classifier line up with a label set.

    Attributes
    ----------
    CONTIGUOUS_INDEX : str
        Column ``i`` is the category at index ``i`` (RT-DETR and D-FINE COCO, LW-DETR Objects365); columns past the
        label set are placeholders.
    CATEGORY_ID : str
        Column ``i`` is the category with dataset category id ``i`` (DETR, RF-DETR, LW-DETR COCO with 91 columns,
        D-FINE Objects365 with 366); columns of reserved or unused ids, such as 0, are placeholders.
    """

    CONTIGUOUS_INDEX = "contiguous_index"
    CATEGORY_ID = "category_id"
