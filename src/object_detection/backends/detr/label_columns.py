from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, cast

import numpy as np
from array_type import BoolArray, Int64Array
from object_detection_format import Coco80Class, Coco90Class, DatasetClass

from ...classes import ClassSet, CustomClass, CustomClasses, DatasetClassSet


@dataclass(frozen=True, eq=False)
class DetrLabelColumns:
    """
    Which class each output column of a checkpoint's classifier scores, read by ``DetrQueryDecoder``.

    Checkpoints of one dataset number their outputs differently: 80 columns in ``Coco80Class`` order, 91 columns
    numbered by ``Coco90Class`` with ``"N/A"`` or the paper's names at unused numbers, 366 Objects365 columns with a
    leading ``"None"`` or a trailing ``"N/A"``. ``for_dataset`` finds the numbering from the checkpoint's ``id2label``
    and checks every name, so detections of every checkpoint come out in the classes of one class set. Columns of no
    class (placeholders) were never trained on an object and are never reported as detections.

    Attributes
    ----------
    class_set : ClassSet
        Class set the columns map onto.
    column_indices : Int64Array
        Class index of each column, ``-1`` for placeholders, shape (K,).

    Raises
    ------
    ValueError
        If ``column_indices`` is not one-dimensional, holds an index outside the class set, or does not give every
        class exactly one column.
    """

    PLACEHOLDER: ClassVar[int] = -1
    PLACEHOLDER_LABELS: ClassVar[frozenset[str]] = frozenset({"n/a", "none", "background", "__background__", ""})
    MISMATCH_REPORT_LIMIT: ClassVar[int] = 5

    class_set: ClassSet
    column_indices: Int64Array

    def __post_init__(self) -> None:
        if self.column_indices.ndim != 1:
            raise ValueError(f"column_indices must be one-dimensional. got shape {self.column_indices.shape}")
        if self.column_indices.size and (
            self.column_indices.min() < self.PLACEHOLDER or self.column_indices.max() >= len(self.class_set)
        ):
            raise ValueError(f"column_indices must be in [-1, {len(self.class_set)}).")
        counts: Int64Array = np.bincount(self.mapped_column_indices, minlength=len(self.class_set)).astype(np.int64)
        if not bool((counts == 1).all()):
            raise ValueError(f"every class of {self.class_set} needs exactly one column.")

    @classmethod
    def from_configuration(
        cls, configuration: Mapping[str, object], dataset: DatasetClassSet | None
    ) -> "DetrLabelColumns":
        """
        Find the class of every column from the ``id2label`` of a checkpoint.

        Parameters
        ----------
        configuration : Mapping[str, object]
            The ``config.json`` of the checkpoint.
        dataset : DatasetClassSet | None
            Dataset the checkpoint was trained on; None takes the labels as the checkpoint's own classes.

        Returns
        -------
        DetrLabelColumns
            Class of every column.

        Raises
        ------
        ValueError
            If there is no ``id2label`` of string labels keyed by integers, or its labels do not match the classes of
            the dataset.
        """
        labels: object = configuration.get("id2label")
        if not isinstance(labels, dict) or not labels:
            raise ValueError("the configuration of the checkpoint has no id2label.")
        id2label: dict[int, str] = {}
        for key, label in cast(dict[object, object], labels).items():
            if not isinstance(label, str) or not str(key).isdigit():
                raise ValueError(f"id2label must map integers to strings. got {key!r}: {label!r}")
            id2label[int(str(key))] = label
        return cls.for_custom_classes(id2label) if dataset is None else cls.for_dataset(id2label, dataset)

    @classmethod
    def for_dataset(cls, id2label: Mapping[int, str], dataset: DatasetClassSet) -> "DetrLabelColumns":
        """
        Map the columns of a checkpoint trained on a public dataset onto the classes of the dataset.

        Columns are numbered by class index or by dataset category id. A numbering fits when every column either names
        the class it stands for (by name or alias) or is a placeholder where no class is expected, and every class has
        a column.

        Parameters
        ----------
        id2label : Mapping[int, str]
            ``id2label`` of the checkpoint configuration, with the keys ``0`` to ``K - 1``.
        dataset : DatasetClassSet
            Dataset the checkpoint was trained on.

        Returns
        -------
        DetrLabelColumns
            Class of every column, by index when both numberings fit, which then agree.

        Raises
        ------
        ValueError
            If the keys are not ``0`` to ``K - 1`` or no numbering fits, naming the first mismatching columns.
        """
        labels: list[str] = cls._ordered_labels(id2label)
        class_set: type[DatasetClass] = dataset.class_type
        by_index: list[int] = [column if column < len(class_set) else cls.PLACEHOLDER for column in range(len(labels))]
        index_mismatches: list[str] = cls._mismatches(labels, class_set, by_index)
        if not index_mismatches:
            return cls(class_set=class_set, column_indices=np.array(by_index, dtype=np.int64))
        used_labels: list[str] = labels if dataset is not DatasetClassSet.COCO80 else cls._without_unused(labels)
        by_category_id: list[int] = cls._indices_by_category_id(class_set, len(labels))
        id_mismatches: list[str] = cls._mismatches(used_labels, class_set, by_category_id)
        if not id_mismatches:
            return cls(class_set=class_set, column_indices=np.array(by_category_id, dtype=np.int64))
        mismatches: list[str] = min(index_mismatches, id_mismatches, key=len)
        raise ValueError(
            f"the {len(labels)} checkpoint labels match the classes of {dataset} neither by index nor by category id; "
            + f"the closer numbering has {len(mismatches)} mismatches: "
            + f"{'; '.join(mismatches[: cls.MISMATCH_REPORT_LIMIT])}. "
            + "Leave dataset_class_set unset for a checkpoint trained on its own classes."
        )

    @classmethod
    def for_custom_classes(cls, id2label: Mapping[int, str]) -> "DetrLabelColumns":
        """
        Take the labels of a checkpoint trained on its own dataset as the classes.

        Every column that is not a placeholder becomes a class, in column order, with the column as category id.

        Parameters
        ----------
        id2label : Mapping[int, str]
            ``id2label`` of the checkpoint configuration, with the keys ``0`` to ``K - 1``.

        Returns
        -------
        DetrLabelColumns
            Columns of the ``CustomClasses``.

        Raises
        ------
        ValueError
            If the keys are not ``0`` to ``K - 1``, every label is a placeholder, or two labels share a name.
        """
        labels: list[str] = cls._ordered_labels(id2label)
        class_set: CustomClasses = CustomClasses(
            tuple(
                CustomClass(category_id=column, label=label)
                for column, label in enumerate(labels)
                if not cls.is_placeholder_label(label)
            )
        )
        indices: list[int] = cls._indices_by_category_id(class_set, len(labels))
        return cls(class_set=class_set, column_indices=np.array(indices, dtype=np.int64))

    @classmethod
    def is_placeholder_label(cls, label: str) -> bool:
        """
        Whether a checkpoint label marks a column of no class, such as ``"N/A"`` or ``"None"``.

        Parameters
        ----------
        label : str
            Label of a column.

        Returns
        -------
        bool
            True for placeholder labels, ignoring case and surrounding whitespace.
        """
        return label.strip().casefold() in cls.PLACEHOLDER_LABELS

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
        Class index of every column that stands for a class, in column order.

        Returns
        -------
        Int64Array
            Indices, shape (C,).
        """
        is_mapped: BoolArray = self.column_indices != self.PLACEHOLDER
        return self.column_indices[is_mapped].astype(np.int64)

    def columns_of(self, class_indices: Int64Array | None) -> Int64Array:
        """
        Columns scoring the given classes, so that only they are ranked.

        Parameters
        ----------
        class_indices : Int64Array | None
            Class indices to keep; None keeps every class.

        Returns
        -------
        Int64Array
            Columns in ascending order, never a placeholder, shape (M,).

        Raises
        ------
        ValueError
            If an index is outside the class set.
        """
        is_mapped: BoolArray = self.column_indices != self.PLACEHOLDER
        if class_indices is not None:
            if class_indices.size and (class_indices.min() < 0 or class_indices.max() >= len(self.class_set)):
                raise ValueError(f"class indices must be in [0, {len(self.class_set)}). got {class_indices}")
            is_mapped &= np.isin(self.column_indices, class_indices)
        return np.flatnonzero(is_mapped).astype(np.int64)

    @staticmethod
    def _ordered_labels(id2label: Mapping[int, str]) -> list[str]:
        if sorted(id2label) != list(range(len(id2label))):
            raise ValueError(f"id2label keys must be 0 to {len(id2label) - 1}. got {sorted(id2label)}")
        return [id2label[column] for column in range(len(id2label))]

    @staticmethod
    def _without_unused(labels: list[str]) -> list[str]:
        """
        Replace the names COCO checkpoints keep for the ``Coco90Class`` numbers without a class by a placeholder label.
        """
        unused: set[Coco90Class] = {member for member in Coco90Class if member.name not in Coco80Class.__members__}
        return [
            "N/A" if (named := Coco90Class.find(label)) in unused and named == column else label
            for column, label in enumerate(labels)
        ]

    @classmethod
    def _indices_by_category_id(cls, class_set: ClassSet, column_count: int) -> list[int]:
        indices: dict[int, int] = {category_id: i for i, category_id in enumerate(class_set.category_ids().tolist())}
        return [indices.get(column, cls.PLACEHOLDER) for column in range(column_count)]

    @classmethod
    def _mismatches(cls, labels: list[str], class_set: ClassSet, expected: list[int]) -> list[str]:
        names: tuple[str, ...] = class_set.labels()
        mismatches: list[str] = []
        mapped: set[int] = set()
        for column, (label, index) in enumerate(zip(labels, expected, strict=True)):
            if index == cls.PLACEHOLDER:
                if not cls.is_placeholder_label(label):
                    mismatches.append(f"column {column} {label!r} stands for no class")
            elif class_set.find(label) != index:
                mismatches.append(f"column {column} {label!r} should be {names[index]!r}")
            else:
                mapped.add(index)
        missing: list[str] = [name for index, name in enumerate(names) if index not in mapped]
        if missing:
            mismatches.append(f"no column for {len(missing)} classes such as {missing[: cls.MISMATCH_REPORT_LIMIT]}")
        return mismatches
