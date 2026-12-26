from enum import StrEnum
from functools import cache

from .label_set import LabelSet


class DatasetLabelSet(StrEnum):
    """
    Label sets of public detection datasets, which checkpoints trained on them are mapped onto.

    Each table cites its source in its module under ``labels/tables``; further datasets (LVIS, Open Images) are added
    as one table and one member each.

    Attributes
    ----------
    COCO : str
        Microsoft COCO, 80 classes with the dataset's category ids 1 to 90.
    OBJECTS365 : str
        Objects365 v2, 365 classes with category ids 1 to 365.
    PASCAL_VOC : str
        PASCAL VOC, 20 classes with category ids 1 to 20.
    """

    COCO = "coco"
    OBJECTS365 = "objects365"
    PASCAL_VOC = "pascal_voc"

    @property
    def label_set(self) -> LabelSet:
        """
        The label set of the dataset, built once per process.

        Returns
        -------
        LabelSet
            Categories named by the value of this member.
        """
        return _build_label_set(self)


@cache
def _build_label_set(dataset: DatasetLabelSet) -> LabelSet:
    match dataset:
        case DatasetLabelSet.COCO:
            from .tables.coco import COCO_CATEGORIES, COCO_RESERVED_CATEGORY_NAMES

            return LabelSet.from_rows(dataset.value, COCO_CATEGORIES, COCO_RESERVED_CATEGORY_NAMES)
        case DatasetLabelSet.OBJECTS365:
            from .tables.objects365 import OBJECTS365_CATEGORIES

            return LabelSet.from_rows(dataset.value, OBJECTS365_CATEGORIES)
        case DatasetLabelSet.PASCAL_VOC:
            from .tables.pascal_voc import PASCAL_VOC_CATEGORIES

            return LabelSet.from_rows(dataset.value, PASCAL_VOC_CATEGORIES)
