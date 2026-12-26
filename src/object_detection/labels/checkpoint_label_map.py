from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import numpy as np
from array_type import BoolArray, Int64Array

from .category import Category
from .label_layout import LabelLayout
from .label_set import LabelSet


@dataclass(frozen=True, eq=False)
class CheckpointLabelMap:
    """
    Which category of a label set each output column of a checkpoint's classifier scores.

    Checkpoints of one dataset number their outputs differently: 80 contiguous columns, 91 columns indexed by COCO
    category id with ``"N/A"`` or the paper's names at unused ids, 366 Objects365 columns with a leading ``"None"`` or a
    trailing ``"N/A"``. ``for_dataset`` finds the layout from the checkpoint's ``id2label`` and checks every name, so
    detections of every checkpoint come out in the categories of one label set. Columns of no category (placeholders)
    were never trained on an object and are never reported as detections.

    Attributes
    ----------
    label_set : LabelSet
        Label set the columns map onto.
    layout : LabelLayout
        How columns line up with the label set.
    column_indices : Int64Array
        Category index of each column, ``-1`` for placeholders, shape (K,).

    Raises
    ------
    ValueError
        If ``column_indices`` is not one-dimensional, holds an index outside the label set, or does not give every
        category exactly one column.
    """

    PLACEHOLDER: ClassVar[int] = -1
    PLACEHOLDER_LABELS: ClassVar[frozenset[str]] = frozenset({"n/a", "none", "background", "__background__", ""})
    MISMATCH_REPORT_LIMIT: ClassVar[int] = 5

    label_set: LabelSet
    layout: LabelLayout
    column_indices: Int64Array

    def __post_init__(self) -> None:
        if self.column_indices.ndim != 1:
            raise ValueError(f"column_indices must be one-dimensional. got shape {self.column_indices.shape}")
        if self.column_indices.size and (
            self.column_indices.min() < self.PLACEHOLDER or self.column_indices.max() >= len(self.label_set)
        ):
            raise ValueError(f"column_indices must be in [-1, {len(self.label_set)}).")
        counts: Int64Array = np.bincount(self.mapped_column_indices, minlength=len(self.label_set)).astype(np.int64)
        if not bool((counts == 1).all()):
            raise ValueError(f"every category of {self.label_set.name!r} needs exactly one column.")

    @classmethod
    def for_dataset(cls, id2label: Mapping[int, str], label_set: LabelSet) -> "CheckpointLabelMap":
        """
        Map the columns of a checkpoint trained on a public dataset onto the dataset's label set.

        Both layouts are tried; a layout fits when every column either names the category it stands for (by canonical
        name or alias) or is a placeholder where the layout expects no category, and every category has a column.

        Parameters
        ----------
        id2label : Mapping[int, str]
            ``id2label`` of the checkpoint configuration, with the keys ``0`` to ``K - 1``.
        label_set : LabelSet
            Label set of the dataset the checkpoint was trained on.

        Returns
        -------
        CheckpointLabelMap
            Mapping in the fitting layout; ``CONTIGUOUS_INDEX`` when both fit, which then map alike.

        Raises
        ------
        ValueError
            If the keys are not ``0`` to ``K - 1`` or no layout fits, naming the first mismatching columns.
        """
        labels: list[str] = cls._ordered_labels(id2label)
        mismatches_by_layout: dict[LabelLayout, list[str]] = {}
        for layout in LabelLayout:
            column_indices, mismatches = cls._match(labels, label_set, layout)
            if not mismatches:
                return cls(label_set=label_set, layout=layout, column_indices=column_indices)
            mismatches_by_layout[layout] = mismatches
        closest: LabelLayout = min(mismatches_by_layout, key=lambda layout: len(mismatches_by_layout[layout]))
        shown: list[str] = mismatches_by_layout[closest][: cls.MISMATCH_REPORT_LIMIT]
        raise ValueError(
            f"the {len(labels)} checkpoint labels do not match the label set {label_set.name!r} in any layout; "
            + f"closest is {closest} with {len(mismatches_by_layout[closest])} mismatches: {'; '.join(shown)}. "
            + "Leave dataset_label_set unset for a checkpoint trained on its own classes."
        )

    @classmethod
    def for_checkpoint(cls, id2label: Mapping[int, str], label_set_name: str) -> "CheckpointLabelMap":
        """
        Take the classes of a checkpoint trained on its own dataset as the label set.

        Every column that is not a placeholder becomes a category, in column order, with the column as category id.

        Parameters
        ----------
        id2label : Mapping[int, str]
            ``id2label`` of the checkpoint configuration, with the keys ``0`` to ``K - 1``.
        label_set_name : str
            Name given to the label set, e.g. the checkpoint path.

        Returns
        -------
        CheckpointLabelMap
            Mapping in the ``CATEGORY_ID`` layout onto the new label set.

        Raises
        ------
        ValueError
            If the keys are not ``0`` to ``K - 1``, every label is a placeholder, or two labels share a name.
        """
        labels: list[str] = cls._ordered_labels(id2label)
        is_category: list[bool] = [not cls.is_placeholder_label(label) for label in labels]
        label_set: LabelSet = LabelSet.from_rows(
            label_set_name,
            [(column, label, ()) for column, label in enumerate(labels) if is_category[column]],
        )
        column_indices: Int64Array = np.full(len(labels), cls.PLACEHOLDER, dtype=np.int64)
        category_columns: Int64Array = np.flatnonzero(np.array(is_category, dtype=np.bool_)).astype(np.int64)
        column_indices[category_columns] = np.arange(len(category_columns), dtype=np.int64)
        return cls(label_set=label_set, layout=LabelLayout.CATEGORY_ID, column_indices=column_indices)

    @classmethod
    def is_placeholder_label(cls, label: str) -> bool:
        """
        Whether a checkpoint label marks a column of no category, such as ``"N/A"`` or ``"None"``.

        Parameters
        ----------
        label : str
            Label of a column.

        Returns
        -------
        bool
            True for placeholder labels, matched like label set names.
        """
        return LabelSet.normalize_name(label) in cls.PLACEHOLDER_LABELS

    @property
    def column_count(self) -> int:
        """
        Number of classifier columns named by the checkpoint.

        Returns
        -------
        int
            ``K``.
        """
        return int(self.column_indices.shape[0])

    @cached_property
    def mapped_column_indices(self) -> Int64Array:
        """
        Category index of every column that maps to a category, in column order.

        Returns
        -------
        Int64Array
            Indices, shape (C,).
        """
        is_mapped: BoolArray = self.column_indices != self.PLACEHOLDER
        return self.column_indices[is_mapped].astype(np.int64)

    def columns_of(self, class_indices: Int64Array | None) -> Int64Array:
        """
        Columns scoring the given categories, so that only they are ranked.

        Parameters
        ----------
        class_indices : Int64Array | None
            Category indices to keep; None keeps every category.

        Returns
        -------
        Int64Array
            Columns in ascending order, never a placeholder, shape (M,).

        Raises
        ------
        ValueError
            If an index is outside the label set.
        """
        is_mapped: BoolArray = self.column_indices != self.PLACEHOLDER
        if class_indices is not None:
            if class_indices.size and (class_indices.min() < 0 or class_indices.max() >= len(self.label_set)):
                raise ValueError(f"class indices must be in [0, {len(self.label_set)}). got {class_indices}")
            is_mapped &= np.isin(self.column_indices, class_indices)
        return np.flatnonzero(is_mapped).astype(np.int64)

    @staticmethod
    def _ordered_labels(id2label: Mapping[int, str]) -> list[str]:
        if sorted(id2label) != list(range(len(id2label))):
            raise ValueError(f"id2label keys must be 0 to {len(id2label) - 1}. got {sorted(id2label)}")
        return [id2label[column] for column in range(len(id2label))]

    @classmethod
    def _match(cls, labels: list[str], label_set: LabelSet, layout: LabelLayout) -> tuple[Int64Array, list[str]]:
        column_indices: Int64Array = np.full(len(labels), cls.PLACEHOLDER, dtype=np.int64)
        mismatches: list[str] = []
        for column, label in enumerate(labels):
            expected: Category | None = cls._expected_category(column, label_set, layout)
            if expected is None:
                is_reserved: bool = layout is LabelLayout.CATEGORY_ID and label_set.is_reserved(column, label)
                if not cls.is_placeholder_label(label) and not is_reserved:
                    mismatches.append(f"column {column} {label!r} stands for no category")
                continue
            if label_set.find_by_name(label) is not expected:
                mismatches.append(f"column {column} {label!r} should be {expected.name!r}")
                continue
            column_indices[column] = expected.index
        mapped: set[int] = set(column_indices[column_indices != cls.PLACEHOLDER].tolist())
        missing: list[str] = [category.name for category in label_set if category.index not in mapped]
        if missing:
            mismatches.append(f"no column for {len(missing)} categories such as {missing[: cls.MISMATCH_REPORT_LIMIT]}")
        return column_indices, mismatches

    @staticmethod
    def _expected_category(column: int, label_set: LabelSet, layout: LabelLayout) -> Category | None:
        match layout:
            case LabelLayout.CONTIGUOUS_INDEX:
                return label_set.categories[column] if column < len(label_set) else None
            case LabelLayout.CATEGORY_ID:
                return label_set.find_by_category_id(column)
