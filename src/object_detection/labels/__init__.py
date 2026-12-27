from object_detection_format import DatasetClass

from .custom_class import CustomClass
from .custom_classes import CustomClasses
from .dataset import DatasetLabelSet

type LabelSet = type[DatasetClass] | CustomClasses
"""
The classes the indices of detections belong to: the enum of a public dataset, such as ``Coco80Class``, or the classes
of a model trained on other data. Both have ``labels``, ``category_ids``, ``find``, ``indices_of`` and a length.
"""

__all__ = ["CustomClass", "CustomClasses", "DatasetLabelSet", "LabelSet"]
