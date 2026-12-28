import numpy as np
import pytest
from array_type import Int64Array
from conftest import load_id2label
from object_detection_format import Coco80Class

from object_detection import CustomClass, CustomClasses, DatasetClassSet
from object_detection.backends.detr.label_columns import DetrLabelColumns

COCO_UNUSED_IDS: list[int] = [12, 26, 29, 30, 45, 66, 68, 69, 71, 83]
COCO_BY_CATEGORY_ID: list[int] = [
    -1
    if category_id in (0, *COCO_UNUSED_IDS)
    else category_id - 1 - sum(unused < category_id for unused in COCO_UNUSED_IDS)
    for category_id in range(91)
]


@pytest.mark.parametrize(
    ("variant", "dataset", "column_indices"),
    [
        # RT-DETR, RT-DETRv2, D-FINE COCO and obj2coco: 80 contiguous columns with Darknet names.
        ("contiguous_coco_darknet_names", DatasetClassSet.COCO80, list(range(80))),
        # RF-DETR, DETR-R101, Deformable, Conditional and DAB-DETR, YOLOS: COCO ids with "N/A" at unused ids.
        ("category_id_coco_placeholders", DatasetClassSet.COCO80, COCO_BY_CATEGORY_ID),
        # DETR-R50 and LW-DETR COCO: COCO ids with the paper's names at unused ids.
        ("category_id_coco_reserved_names", DatasetClassSet.COCO80, COCO_BY_CATEGORY_ID),
        # D-FINE Objects365: "None" at 0, then category ids 1 to 365.
        ("category_id_objects365_leading_none", DatasetClassSet.OBJECTS365, [-1, *range(365)]),
        # LW-DETR Objects365: 365 contiguous columns, then "N/A".
        ("contiguous_objects365_trailing_na", DatasetClassSet.OBJECTS365, [*range(365), -1]),
    ],
)
def test_every_real_label_variant_maps_onto_its_dataset(
    variant: str, dataset: DatasetClassSet, column_indices: list[int]
) -> None:
    label_columns: DetrLabelColumns = DetrLabelColumns.for_dataset(load_id2label(variant), dataset)
    assert label_columns.class_set == dataset.class_type
    assert label_columns.column_indices.tolist() == column_indices
    assert label_columns.column_count == len(column_indices)
    assert sorted(label_columns.mapped_column_indices.tolist()) == list(range(len(dataset.class_type)))


def test_every_coco_variant_gives_person_and_toothbrush_the_same_class() -> None:
    columns_by_variant: dict[str, tuple[int, int]] = {
        "contiguous_coco_darknet_names": (0, 79),
        "category_id_coco_placeholders": (1, 90),
        "category_id_coco_reserved_names": (1, 90),
    }
    for variant, (person_column, toothbrush_column) in columns_by_variant.items():
        label_columns: DetrLabelColumns = DetrLabelColumns.for_dataset(load_id2label(variant), DatasetClassSet.COCO80)
        assert label_columns.column_indices[person_column] == Coco80Class.PERSON
        assert label_columns.column_indices[toothbrush_column] == Coco80Class.TOOTHBRUSH


def test_darknet_names_map_onto_canonical_coco_classes() -> None:
    label_columns: DetrLabelColumns = DetrLabelColumns.for_dataset(
        load_id2label("contiguous_coco_darknet_names"), DatasetClassSet.COCO80
    )
    assert label_columns.column_indices[3] == Coco80Class.MOTORCYCLE
    assert label_columns.column_indices[62] == Coco80Class.TV


def test_objects365_variants_agree_on_classes() -> None:
    leading: DetrLabelColumns = DetrLabelColumns.for_dataset(
        load_id2label("category_id_objects365_leading_none"), DatasetClassSet.OBJECTS365
    )
    trailing: DetrLabelColumns = DetrLabelColumns.for_dataset(
        load_id2label("contiguous_objects365_trailing_na"), DatasetClassSet.OBJECTS365
    )
    np.testing.assert_array_equal(leading.column_indices[1:], trailing.column_indices[:365])


def test_labels_of_another_dataset_are_rejected_with_the_closest_numbering() -> None:
    with pytest.raises(ValueError, match="match the classes of objects365 neither by index nor by category id"):
        DetrLabelColumns.for_dataset(load_id2label("contiguous_coco_darknet_names"), DatasetClassSet.OBJECTS365)


def test_a_missing_class_is_rejected() -> None:
    id2label: dict[int, str] = load_id2label("contiguous_coco_darknet_names")
    del id2label[79]
    with pytest.raises(ValueError, match="no column for 1 classes"):
        DetrLabelColumns.for_dataset(id2label, DatasetClassSet.COCO80)


def test_a_misnamed_column_is_rejected() -> None:
    id2label: dict[int, str] = load_id2label("category_id_coco_placeholders")
    id2label[12] = "car"
    with pytest.raises(ValueError, match="column 12 'car' stands for no class"):
        DetrLabelColumns.for_dataset(id2label, DatasetClassSet.COCO80)


def test_id2label_keys_must_be_contiguous() -> None:
    with pytest.raises(ValueError, match="keys must be 0 to 1"):
        DetrLabelColumns.for_dataset({0: "person", 2: "bicycle"}, DatasetClassSet.COCO80)


def test_reserved_names_are_placeholders_at_their_own_ids_only() -> None:
    id2label: dict[int, str] = load_id2label("category_id_coco_reserved_names")
    assert (id2label[12], id2label[26]) == ("street sign", "hat")
    id2label[12] = " Street  Sign"
    DetrLabelColumns.for_dataset(id2label, DatasetClassSet.COCO80)
    id2label[12] = "hat"
    with pytest.raises(ValueError, match="column 12 'hat' stands for no class"):
        DetrLabelColumns.for_dataset(id2label, DatasetClassSet.COCO80)
    id2label = load_id2label("contiguous_objects365_trailing_na")
    id2label[12] = "street sign"
    with pytest.raises(ValueError, match="column 12 'street sign' should be"):
        DetrLabelColumns.for_dataset(id2label, DatasetClassSet.OBJECTS365)


def test_a_checkpoint_of_its_own_classes_becomes_a_class_set() -> None:
    label_columns: DetrLabelColumns = DetrLabelColumns.for_custom_classes({0: "N/A", 1: "helmet", 2: "vest", 3: "None"})
    assert label_columns.class_set == CustomClasses((CustomClass(1, "helmet"), CustomClass(2, "vest")))
    assert label_columns.column_indices.tolist() == [-1, 0, 1, -1]


def test_a_checkpoint_of_placeholders_only_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one class"):
        DetrLabelColumns.for_custom_classes({0: "N/A"})


def test_columns_of_skips_placeholders_and_filters_classes() -> None:
    label_columns: DetrLabelColumns = DetrLabelColumns.for_dataset(
        load_id2label("category_id_coco_placeholders"), DatasetClassSet.COCO80
    )
    every_column: Int64Array = label_columns.columns_of(None)
    assert len(every_column) == 80
    assert 0 not in every_column.tolist()
    assert 12 not in every_column.tolist()
    person_and_car: Int64Array = label_columns.columns_of(
        np.array([Coco80Class.CAR, Coco80Class.PERSON], dtype=np.int64)
    )
    assert person_and_car.tolist() == [1, 3]
    with pytest.raises(ValueError, match="class indices"):
        label_columns.columns_of(np.array([80], dtype=np.int64))


def test_every_class_needs_one_column() -> None:
    with pytest.raises(ValueError, match="exactly one column"):
        DetrLabelColumns(Coco80Class, np.zeros(80, dtype=np.int64))
    for index in (-2, 80):
        with pytest.raises(ValueError, match="must be in"):
            DetrLabelColumns(Coco80Class, np.array([*range(80), index]))
