import numpy as np
import pytest

from object_detection import Category, DatasetLabelSet, LabelSet

COCO_UNUSED_IDS: set[int] = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}


def test_coco_has_the_80_categories_with_their_dataset_ids() -> None:
    coco: LabelSet = DatasetLabelSet.COCO.label_set
    assert len(coco) == 80
    assert coco.category_ids.tolist() == sorted(set(range(1, 91)) - COCO_UNUSED_IDS)
    assert coco.category(0) == Category(label_set_name="coco", index=0, category_id=1, name="person")
    assert coco.category(79).name == "toothbrush"
    assert coco.find_by_category_id(90) == coco.category(79)
    assert set(coco.reserved_category_names) == COCO_UNUSED_IDS


def test_objects365_has_365_categories_numbered_from_one() -> None:
    objects365: LabelSet = DatasetLabelSet.OBJECTS365.label_set
    assert len(objects365) == 365
    assert objects365.category_ids.tolist() == list(range(1, 366))
    assert objects365.names[:3] == ("Person", "Sneakers", "Chair")
    assert objects365.names[-1] == "Table Tennis"


def test_pascal_voc_has_the_20_devkit_classes() -> None:
    voc: LabelSet = DatasetLabelSet.PASCAL_VOC.label_set
    assert len(voc) == 20
    assert voc.names[0] == "aeroplane"
    assert voc.names[-1] == "tvmonitor"
    assert voc.category_ids.tolist() == list(range(1, 21))


def test_label_sets_are_built_once() -> None:
    assert DatasetLabelSet.COCO.label_set is DatasetLabelSet.COCO.label_set


@pytest.mark.parametrize(
    ("dataset", "name", "canonical"),
    [
        (DatasetLabelSet.COCO, "motorbike", "motorcycle"),
        (DatasetLabelSet.COCO, "  Dining   Table ", "dining table"),
        (DatasetLabelSet.COCO, "tvmonitor", "tv"),
        (DatasetLabelSet.OBJECTS365, "Moniter/TV", "Monitor/TV"),
        (DatasetLabelSet.OBJECTS365, "dinning table", "Dining Table"),
        (DatasetLabelSet.OBJECTS365, "Table Tennis ", "Table Tennis"),
        (DatasetLabelSet.PASCAL_VOC, "couch", "sofa"),
    ],
)
def test_names_match_by_alias_case_and_whitespace(dataset: DatasetLabelSet, name: str, canonical: str) -> None:
    category: Category | None = dataset.label_set.find_by_name(name)
    assert category is not None
    assert category.name == canonical


def test_indices_of_keeps_the_order_and_rejects_unknown_names() -> None:
    coco: LabelSet = DatasetLabelSet.COCO.label_set
    np.testing.assert_array_equal(coco.indices_of(["car", "person"]), [2, 0])
    with pytest.raises(KeyError, match="unicorn"):
        coco.indices_of(["person", "unicorn"])


def test_reserved_names_are_recognized_at_their_ids_only() -> None:
    coco: LabelSet = DatasetLabelSet.COCO.label_set
    assert coco.is_reserved(12, "Street Sign")
    assert not coco.is_reserved(12, "hat")
    assert not coco.is_reserved(1, "person")
    assert coco.find_by_category_id(12) is None


def test_category_index_out_of_range() -> None:
    with pytest.raises(IndexError):
        DatasetLabelSet.PASCAL_VOC.label_set.category(20)


def test_label_set_rejects_inconsistent_categories() -> None:
    with pytest.raises(ValueError, match="unique after normalization"):
        LabelSet.from_rows("custom", [(1, "car", ()), (2, "truck", ("Car",))])
    with pytest.raises(ValueError, match="category ids"):
        LabelSet.from_rows("custom", [(1, "car", ()), (1, "truck", ())])
    with pytest.raises(ValueError, match="reserved category ids"):
        LabelSet.from_rows("custom", [(1, "car", ())], {1: "old car"})
    with pytest.raises(ValueError, match="at least one category"):
        LabelSet.from_rows("custom", [])
    with pytest.raises(ValueError, match="index 0"):
        LabelSet(name="custom", categories=(Category(label_set_name="custom", index=1, category_id=1, name="car"),))


def test_category_rejects_negative_ids_and_blank_names() -> None:
    with pytest.raises(ValueError, match="negative"):
        Category(label_set_name="coco", index=-1, category_id=1, name="person")
    with pytest.raises(ValueError, match="blank"):
        Category(label_set_name="coco", index=0, category_id=1, name=" ")


def test_aliases_do_not_affect_equality() -> None:
    assert Category("coco", 3, 4, "motorcycle", ("motorbike",)) == Category("coco", 3, 4, "motorcycle")
