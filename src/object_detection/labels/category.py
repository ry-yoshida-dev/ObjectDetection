from dataclasses import dataclass, field


@dataclass(frozen=True)
class Category:
    """
    One class of a label set, identified the same way by every checkpoint trained on that label set.

    Two detections of different checkpoints of one dataset carry equal categories, so their classes compare directly.

    Attributes
    ----------
    label_set_name : str
        Name of the label set the category belongs to, e.g. ``"coco"``.
    index : int
        Contiguous position in the label set, from 0.
    category_id : int
        Identifier the dataset itself gives the category, e.g. the ``id`` of a COCO ``categories`` entry (1 to 90, with
        gaps).
    name : str
        Canonical name.
    aliases : tuple[str, ...]
        Other spellings checkpoints use for the category, e.g. ``"motorbike"`` for COCO ``"motorcycle"``; not compared.

    Raises
    ------
    ValueError
        If ``index`` or ``category_id`` is negative, or ``label_set_name`` or ``name`` is blank.
    """

    label_set_name: str
    index: int
    category_id: int
    name: str
    aliases: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        if self.index < 0 or self.category_id < 0:
            raise ValueError(f"index and category_id must not be negative. got ({self.index}, {self.category_id})")
        if not self.label_set_name.strip() or not self.name.strip():
            raise ValueError(f"label_set_name and name must not be blank. got ({self.label_set_name!r}, {self.name!r})")
