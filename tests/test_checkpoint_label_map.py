import numpy as np
import pytest
from array_type import Int64Array
from conftest import load_id2label

from object_detection import CheckpointLabelMap, DatasetLabelSet, LabelLayout, LabelSet

COCO: LabelSet = DatasetLabelSet.COCO.label_set
OBJECTS365: LabelSet = DatasetLabelSet.OBJECTS365.label_set


@pytest.mark.parametrize(
    ("variant", "dataset", "layout", "column_count", "placeholder_columns"),
    [
        # RT-DETR, RT-DETRv2, D-FINE COCO and obj2coco: 80 contiguous columns with Darknet names.
        ("contiguous_coco_darknet_names", DatasetLabelSet.COCO, LabelLayout.CONTIGUOUS_INDEX, 80, []),
        # RF-DETR, DETR-R101, Deformable, Conditional and DAB-DETR, YOLOS: COCO ids with "N/A" at unused ids.
        (
            "category_id_coco_placeholders",
            DatasetLabelSet.COCO,
            LabelLayout.CATEGORY_ID,
            91,
            [0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83],
        ),
        # DETR-R50 and LW-DETR COCO: COCO ids with the paper's names at unused ids.
        (
            "category_id_coco_reserved_names",
            DatasetLabelSet.COCO,
            LabelLayout.CATEGORY_ID,
            91,
            [0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83],
        ),
        # D-FINE Objects365: "None" at 0, then category ids 1 to 365.
        ("category_id_objects365_leading_none", DatasetLabelSet.OBJECTS365, LabelLayout.CATEGORY_ID, 366, [0]),
        # LW-DETR Objects365: 365 contiguous columns, then "N/A".
        ("contiguous_objects365_trailing_na", DatasetLabelSet.OBJECTS365, LabelLayout.CONTIGUOUS_INDEX, 366, [365]),
    ],
)
def test_every_real_label_variant_maps_onto_its_dataset(
    variant: str, dataset: DatasetLabelSet, layout: LabelLayout, column_count: int, placeholder_columns: list[int]
) -> None:
    label_map: CheckpointLabelMap = CheckpointLabelMap.for_dataset(load_id2label(variant), dataset.label_set)
    assert label_map.layout is layout
    assert label_map.column_count == column_count
    assert np.flatnonzero(label_map.column_indices == CheckpointLabelMap.PLACEHOLDER).tolist() == placeholder_columns
    assert sorted(label_map.mapped_column_indices.tolist()) == list(range(len(dataset.label_set)))


def test_every_coco_variant_puts_person_and_toothbrush_in_the_same_category() -> None:
    columns_by_variant: dict[str, tuple[int, int]] = {
        "contiguous_coco_darknet_names": (0, 79),
        "category_id_coco_placeholders": (1, 90),
        "category_id_coco_reserved_names": (1, 90),
    }
    for variant, (person_column, toothbrush_column) in columns_by_variant.items():
        label_map: CheckpointLabelMap = CheckpointLabelMap.for_dataset(load_id2label(variant), COCO)
        assert COCO.category(int(label_map.column_indices[person_column])).name == "person"
        assert COCO.category(int(label_map.column_indices[toothbrush_column])).category_id == 90


def test_darknet_names_map_onto_canonical_coco_categories() -> None:
    label_map: CheckpointLabelMap = CheckpointLabelMap.for_dataset(load_id2label("contiguous_coco_darknet_names"), COCO)
    assert COCO.category(int(label_map.column_indices[3])).name == "motorcycle"
    assert COCO.category(int(label_map.column_indices[62])).name == "tv"


def test_objects365_variants_agree_on_categories() -> None:
    leading: CheckpointLabelMap = CheckpointLabelMap.for_dataset(
        load_id2label("category_id_objects365_leading_none"), OBJECTS365
    )
    trailing: CheckpointLabelMap = CheckpointLabelMap.for_dataset(
        load_id2label("contiguous_objects365_trailing_na"), OBJECTS365
    )
    np.testing.assert_array_equal(leading.column_indices[1:], trailing.column_indices[:365])


def test_labels_of_another_dataset_are_rejected_with_the_closest_layout() -> None:
    with pytest.raises(ValueError, match="do not match the label set 'objects365'"):
        CheckpointLabelMap.for_dataset(load_id2label("contiguous_coco_darknet_names"), OBJECTS365)


def test_a_missing_category_is_rejected() -> None:
    id2label: dict[int, str] = load_id2label("contiguous_coco_darknet_names")
    del id2label[79]
    with pytest.raises(ValueError, match="no column for 1 categories"):
        CheckpointLabelMap.for_dataset(id2label, COCO)


def test_a_misnamed_column_is_rejected() -> None:
    id2label: dict[int, str] = load_id2label("category_id_coco_placeholders")
    id2label[12] = "car"
    with pytest.raises(ValueError, match="column 12 'car' stands for no category"):
        CheckpointLabelMap.for_dataset(id2label, COCO)


def test_id2label_keys_must_be_contiguous() -> None:
    with pytest.raises(ValueError, match="keys must be 0 to 1"):
        CheckpointLabelMap.for_dataset({0: "person", 2: "bicycle"}, COCO)


def test_a_checkpoint_of_its_own_classes_becomes_a_label_set() -> None:
    label_map: CheckpointLabelMap = CheckpointLabelMap.for_checkpoint(
        {0: "N/A", 1: "helmet", 2: "vest", 3: "None"}, "my/safety-model"
    )
    assert label_map.layout is LabelLayout.CATEGORY_ID
    assert label_map.label_set.name == "my/safety-model"
    assert label_map.label_set.names == ("helmet", "vest")
    assert label_map.label_set.category_ids.tolist() == [1, 2]
    assert label_map.column_indices.tolist() == [-1, 0, 1, -1]


def test_a_checkpoint_of_placeholders_only_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one category"):
        CheckpointLabelMap.for_checkpoint({0: "N/A"}, "empty")


def test_columns_of_skips_placeholders_and_filters_classes() -> None:
    label_map: CheckpointLabelMap = CheckpointLabelMap.for_dataset(load_id2label("category_id_coco_placeholders"), COCO)
    every_column: Int64Array = label_map.columns_of(None)
    assert len(every_column) == 80
    assert 0 not in every_column.tolist()
    assert 12 not in every_column.tolist()
    person_and_car: Int64Array = label_map.columns_of(COCO.indices_of(["car", "person"]))
    assert person_and_car.tolist() == [1, 3]
    with pytest.raises(ValueError, match="class indices"):
        label_map.columns_of(np.array([80], dtype=np.int64))


def test_a_map_must_give_every_category_one_column() -> None:
    with pytest.raises(ValueError, match="exactly one column"):
        CheckpointLabelMap(
            label_set=DatasetLabelSet.PASCAL_VOC.label_set,
            layout=LabelLayout.CONTIGUOUS_INDEX,
            column_indices=np.zeros(20, dtype=np.int64),
        )
