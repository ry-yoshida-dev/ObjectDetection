from enum import StrEnum


class DetrPlaceholderLabel(StrEnum):
    """
    Labels a checkpoint gives classifier columns that stand for no class, as ``DetrLabelColumns`` compares them: in
    lower case.
    """

    NOT_AVAILABLE = "n/a"
    NONE = "none"
    BACKGROUND = "background"
    DUNDER_BACKGROUND = "__background__"
    BLANK = ""
