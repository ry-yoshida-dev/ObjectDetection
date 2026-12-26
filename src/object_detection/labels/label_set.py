from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from array_type import Int64Array

from .category import Category
from .category_row import CategoryRow


@dataclass(frozen=True, eq=False)
class LabelSet:
    """
    The classes of one dataset in a fixed order, looked up by contiguous index, dataset category id or name.

    Names are matched after collapsing whitespace and ignoring case, and every alias of a category matches it too, so
    the spellings of different checkpoints (``"motorbike"``, ``"Motorcycle"``) resolve to one category.

    Attributes
    ----------
    name : str
        Name of the label set, e.g. ``"coco"``, recorded in every category.
    categories : tuple[Category, ...]
        Categories in index order.
    reserved_category_names : Mapping[int, str]
        Category ids the dataset reserves without annotating them, with their names, e.g. COCO id 12
        ``"street sign"``; checkpoints may keep an untrained output for each.

    Raises
    ------
    ValueError
        If the name is blank, there is no category, a category belongs to another label set or sits at another index,
        category ids or matched names repeat, or a reserved id is also a category id.
    """

    name: str
    categories: tuple[Category, ...]
    reserved_category_names: Mapping[int, str] = field(default_factory=dict[int, str])

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name must not be blank.")
        if not self.categories:
            raise ValueError(f"label set {self.name!r} needs at least one category.")
        for index, category in enumerate(self.categories):
            if category.index != index or category.label_set_name != self.name:
                raise ValueError(f"category {category} must have index {index} and label set {self.name!r}.")
        category_ids: list[int] = [category.category_id for category in self.categories]
        if len(set(category_ids)) != len(category_ids):
            raise ValueError(f"category ids of {self.name!r} must be unique.")
        reserved_ids: set[int] = set(self.reserved_category_names) & set(category_ids)
        if reserved_ids:
            raise ValueError(f"reserved category ids {sorted(reserved_ids)} of {self.name!r} are also category ids.")
        matched_names: list[str] = [
            self.normalize_name(name) for category in self.categories for name in (category.name, *category.aliases)
        ]
        if len(set(matched_names)) != len(matched_names):
            repeated: list[str] = sorted({name for name in matched_names if matched_names.count(name) > 1})
            raise ValueError(f"names and aliases of {self.name!r} must be unique after normalization. got {repeated}")

    @classmethod
    def from_rows(
        cls, name: str, rows: Sequence[CategoryRow], reserved_category_names: Mapping[int, str] | None = None
    ) -> "LabelSet":
        """
        Build a label set from a label table.

        Parameters
        ----------
        name : str
            Name of the label set.
        rows : Sequence[CategoryRow]
            Category id, canonical name and aliases of every category, in index order.
        reserved_category_names : Mapping[int, str] | None
            Reserved category ids with their names; None reserves none.

        Returns
        -------
        LabelSet
            Validated label set.
        """
        return cls(
            name=name,
            categories=tuple(
                Category(label_set_name=name, index=index, category_id=category_id, name=label, aliases=aliases)
                for index, (category_id, label, aliases) in enumerate(rows)
            ),
            reserved_category_names={} if reserved_category_names is None else dict(reserved_category_names),
        )

    @staticmethod
    def normalize_name(name: str) -> str:
        """
        Key names are matched by: whitespace collapsed to single spaces and trimmed, case folded.

        Parameters
        ----------
        name : str
            Class name.

        Returns
        -------
        str
            Matching key.
        """
        return " ".join(name.split()).casefold()

    def __len__(self) -> int:
        return len(self.categories)

    def __iter__(self) -> Iterator[Category]:
        return iter(self.categories)

    @cached_property
    def names(self) -> tuple[str, ...]:
        """
        Canonical names in index order.

        Returns
        -------
        tuple[str, ...]
            One name per category.
        """
        return tuple(category.name for category in self.categories)

    @cached_property
    def category_ids(self) -> Int64Array:
        """
        Dataset category id of every index, for vectorized conversion of indices.

        Returns
        -------
        Int64Array
            Category ids in index order, shape (C,).
        """
        return np.array([category.category_id for category in self.categories], dtype=np.int64)

    def category(self, index: int) -> Category:
        """
        Category at a contiguous index.

        Parameters
        ----------
        index : int
            Index in ``[0, len(self))``.

        Returns
        -------
        Category
            Category at the index.

        Raises
        ------
        IndexError
            If the index is out of range.
        """
        if not 0 <= index < len(self.categories):
            raise IndexError(f"{self.name!r} has indices in [0, {len(self.categories)}). got {index}")
        return self.categories[index]

    def find_by_category_id(self, category_id: int) -> Category | None:
        """
        Category with a dataset category id, if the dataset annotates one.

        Parameters
        ----------
        category_id : int
            Dataset category id.

        Returns
        -------
        Category | None
            The category, or None for reserved and unknown ids.
        """
        return self._categories_by_id.get(category_id)

    def find_by_name(self, name: str) -> Category | None:
        """
        Category whose canonical name or alias matches a name.

        Parameters
        ----------
        name : str
            Class name in any spelling the label set knows.

        Returns
        -------
        Category | None
            The category, or None when no name matches.
        """
        return self._categories_by_name.get(self.normalize_name(name))

    def indices_of(self, names: Iterable[str]) -> Int64Array:
        """
        Contiguous indices of classes given by name.

        Parameters
        ----------
        names : Iterable[str]
            Class names or aliases.

        Returns
        -------
        Int64Array
            Index of each name, in the given order, shape (N,).

        Raises
        ------
        KeyError
            If a name matches no category.
        """
        name_list: list[str] = list(names)
        matches: list[Category | None] = [self.find_by_name(name) for name in name_list]
        unknown: list[str] = [name for name, match in zip(name_list, matches, strict=True) if match is None]
        if unknown:
            raise KeyError(f"{self.name!r} has no classes named {unknown}.")
        return np.array([match.index for match in matches if match is not None], dtype=np.int64)

    def is_reserved(self, category_id: int, name: str) -> bool:
        """
        Whether a category id is reserved by the dataset and a name is its reserved name.

        Parameters
        ----------
        category_id : int
            Dataset category id.
        name : str
            Class name.

        Returns
        -------
        bool
            True for, e.g., COCO id 12 named ``"street sign"``.
        """
        reserved_name: str | None = self.reserved_category_names.get(category_id)
        return reserved_name is not None and self.normalize_name(reserved_name) == self.normalize_name(name)

    @cached_property
    def _categories_by_id(self) -> dict[int, Category]:
        return {category.category_id: category for category in self.categories}

    @cached_property
    def _categories_by_name(self) -> dict[str, Category]:
        return {
            self.normalize_name(name): category
            for category in self.categories
            for name in (category.name, *category.aliases)
        }

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, categories={len(self.categories)})"
