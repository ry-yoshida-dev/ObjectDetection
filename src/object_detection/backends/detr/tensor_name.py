from enum import StrEnum


class DetrTensorName(StrEnum):
    """
    Inputs and outputs of a DETR model, by the names ``transformers`` and exported models give them.

    Attributes
    ----------
    PIXEL_VALUES : str
        Processed images, the only input.
    LOGITS : str
        Class logits of every query.
    PRED_BOXES : str
        Box of every query.
    """

    PIXEL_VALUES = "pixel_values"
    LOGITS = "logits"
    PRED_BOXES = "pred_boxes"
