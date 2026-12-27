from enum import StrEnum

from object_detection_format import Coco80Class, DatasetClass, Objects365Class, PersonClass


class DatasetClassSet(StrEnum):
    """
    Classes of public detection datasets a detector can report, chosen by ``dataset_class_set`` of the settings.

    Attributes
    ----------
    COCO80 : str
        The 80 classes of COCO, whatever the numbering of the checkpoint's outputs.
    OBJECTS365 : str
        The 365 classes of Objects365 v2.
    PERSON : str
        People only, for detectors trained on that one class of one or more datasets.
    """

    COCO80 = "coco80"
    OBJECTS365 = "objects365"
    PERSON = "person"

    @property
    def class_type(self) -> type[DatasetClass]:
        """
        Enum of the classes, which the detections carry as their class set.

        Returns
        -------
        type[DatasetClass]
            Enum numbered from 0 without gaps, whose values are the class indices of detections.
        """
        match self:
            case DatasetClassSet.COCO80:
                return Coco80Class
            case DatasetClassSet.OBJECTS365:
                return Objects365Class
            case DatasetClassSet.PERSON:
                return PersonClass
