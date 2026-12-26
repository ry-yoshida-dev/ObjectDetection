"""
PASCAL Visual Object Classes (VOC 2007 and 2012) object detection categories.

Order follows the class list of the VOC development kit (``VOCcode/VOCinit.m``), which is alphabetical. VOC numbers no
categories, so category ids are 1 to 20 in that order, leaving 0 to the background as COCO-style conversions do. Aliases
are the COCO names of the same classes.
"""

from ..category_row import CategoryRow

PASCAL_VOC_CATEGORIES: tuple[CategoryRow, ...] = (
    (1, "aeroplane", ("airplane",)),
    (2, "bicycle", ()),
    (3, "bird", ()),
    (4, "boat", ()),
    (5, "bottle", ()),
    (6, "bus", ()),
    (7, "car", ()),
    (8, "cat", ()),
    (9, "chair", ()),
    (10, "cow", ()),
    (11, "diningtable", ("dining table",)),
    (12, "dog", ()),
    (13, "horse", ()),
    (14, "motorbike", ("motorcycle",)),
    (15, "person", ()),
    (16, "pottedplant", ("potted plant",)),
    (17, "sheep", ()),
    (18, "sofa", ("couch",)),
    (19, "train", ()),
    (20, "tvmonitor", ("tv",)),
)
