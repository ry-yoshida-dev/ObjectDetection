from dataclasses import dataclass


@dataclass(frozen=True)
class CustomClass:
    """
    One object class of a model trained on its own dataset, which no enum lists.

    Attributes
    ----------
    category_id : int
        Id of the class in the data the model was trained on.
    label : str
        Name of the class.
    aliases : tuple[str, ...]
        Other names the class is found by.

    Raises
    ------
    ValueError
        If ``category_id`` is negative or ``label`` is blank.
    """

    category_id: int
    label: str
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.category_id < 0:
            raise ValueError(f"category_id must not be negative. got {self.category_id}")
        if not self.label.strip():
            raise ValueError("label must not be blank.")
