import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from object_detection_format import Coco80Class, Coco90Class, Objects365Class

from object_detection import (
    CustomClass,
    CustomClasses,
    DatasetLabelSet,
    LabelSet,
)

type ClassRow = tuple[int, int, str, list[str]]
"""Index, category id, label and aliases of one class, as this package published them before its classes were enums."""


def published(file_name: str) -> dict[str, object]:
    path: Path = Path(__file__).parent / "data" / "label_tables" / file_name
    return cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))


def published_classes(file_name: str) -> list[ClassRow]:
    return cast("list[ClassRow]", published(file_name)["classes"])


@pytest.mark.parametrize(
    ("label_set", "file_name", "count"), [(Coco80Class, "coco.json", 80), (Objects365Class, "objects365.json", 365)]
)
def test_classes_keep_their_index_category_id_and_every_spelling(
    label_set: LabelSet, file_name: str, count: int
) -> None:
    rows: list[ClassRow] = published_classes(file_name)
    assert len(label_set) == len(rows) == count
    assert [index for index, _, _, _ in rows] == list(range(count))
    assert label_set.category_ids().tolist() == [category_id for _, category_id, _, _ in rows]
    for index, _, label, aliases in rows:
        for spelling in (label, *aliases):
            for written in (spelling, spelling.upper(), spelling.lower(), f"  {spelling.replace(' ', '   ')} "):
                assert label_set.find(written) == index, written


def test_ten_coco_numbers_have_no_class() -> None:
    unused: dict[str, str] = {
        str(member.value): member.label for member in Coco90Class if member.name not in Coco80Class.__members__
    }
    assert unused == published("coco.json")["reserved"]


def test_every_label_set_has_the_same_interface() -> None:
    helmets: CustomClasses = CustomClasses((CustomClass(3, "helmet"),))
    label_sets: tuple[LabelSet, ...] = (Coco80Class, Objects365Class, helmets)
    for label_set in label_sets:
        labels: tuple[str, ...] = label_set.labels()
        assert len(label_set) == len(labels) == len(label_set.category_ids())
        np.testing.assert_array_equal(label_set.indices_of(labels), np.arange(len(labels)))
        with pytest.raises(KeyError, match="unicorn"):
            label_set.indices_of([labels[0], "unicorn"])


def test_dataset_label_sets_give_their_enum() -> None:
    assert DatasetLabelSet.COCO80.class_type is Coco80Class
    assert DatasetLabelSet.OBJECTS365.class_type is Objects365Class


def test_custom_classes_are_equal_when_their_members_are() -> None:
    helmets: CustomClasses = CustomClasses((CustomClass(0, "helmet"),))
    assert helmets == CustomClasses((CustomClass(0, "helmet"),))
    assert helmets != CustomClasses((CustomClass(0, "vest"),))


def test_custom_classes_match_names_of_any_script() -> None:
    classes: CustomClasses = CustomClasses((CustomClass(4, "人"), CustomClass(7, "Hard  Hat", ("helmet",))))
    assert classes.labels() == ("人", "Hard  Hat")
    assert classes.category_ids().tolist() == [4, 7]
    assert [classes.find(name) for name in ("人", " hard hat", "HELMET", "車")] == [0, 1, 1, None]


def test_custom_classes_reject_inconsistent_classes() -> None:
    with pytest.raises(ValueError, match="unique after normalization"):
        CustomClasses((CustomClass(1, "car"), CustomClass(2, "truck", ("Car",))))
    with pytest.raises(ValueError, match="category ids"):
        CustomClasses((CustomClass(1, "car"), CustomClass(1, "truck")))
    with pytest.raises(ValueError, match="at least one class"):
        CustomClasses(())
    with pytest.raises(ValueError, match="negative"):
        CustomClass(-1, "person")
    with pytest.raises(ValueError, match="blank"):
        CustomClass(0, " ")
