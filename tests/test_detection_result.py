import numpy as np
import pytest
from geometry import Box2DFormat, Boxes2D

from object_detection import DatasetLabelSet, Detection, DetectionResult, ImageSize, LabelSet

COCO: LabelSet = DatasetLabelSet.COCO.label_set
IMAGE_SIZE: ImageSize = ImageSize(width=100, height=50)


def make_result() -> DetectionResult:
    return DetectionResult.from_xyxy(
        xyxy=np.array([[10, 10, 30, 30], [-5, 0, 120, 60], [40, 40, 40, 45], [50, 5, 60, 20]], dtype=np.float64),
        confidences=np.array([0.9, 0.8, 0.7, 0.95]),
        class_indices=np.array([0, 2, 0, 3], dtype=np.int64),
        label_set=COCO,
        image_size=IMAGE_SIZE,
    )


def test_boxes_are_clipped_and_empty_ones_dropped() -> None:
    result: DetectionResult = make_result()
    assert len(result) == 3
    np.testing.assert_allclose(result.xyxy[1], [0, 0, 100, 50])
    assert result.class_indices.tolist() == [0, 2, 3]


def test_classes_are_exposed_by_name_index_and_dataset_id() -> None:
    result: DetectionResult = make_result()
    assert result.class_names == ("person", "car", "motorcycle")
    assert result.category_ids.tolist() == [1, 3, 4]
    detections: list[Detection] = list(result)
    assert detections[2].category == COCO.category(3)
    assert detections[2].class_name == "motorcycle"
    assert detections[0].confidence == pytest.approx(0.9)
    np.testing.assert_allclose(detections[0].box.value, [10, 10, 30, 30])


def test_filters_and_sorting() -> None:
    result: DetectionResult = make_result()
    assert result.filter_by_class_names(["person", "motorbike"]).class_names == ("person", "motorcycle")
    assert len(result.filter_by_confidence(0.85)) == 2
    assert result.sort_by_confidence().confidences.tolist() == pytest.approx([0.95, 0.9, 0.8])
    with pytest.raises(KeyError):
        result.filter_by_class_names(["unicorn"])


def test_empty_result() -> None:
    result: DetectionResult = DetectionResult.empty(COCO, IMAGE_SIZE)
    assert len(result) == 0
    assert result.xyxy.shape == (0, 4)
    assert result.class_names == ()
    assert list(result) == []


def test_validation() -> None:
    boxes: Boxes2D = Boxes2D.register(value=np.array([[0.0, 0.0, 1.0, 1.0]]), box2d_format=Box2DFormat.XYXY)
    with pytest.raises(ValueError, match="class_indices must be in"):
        DetectionResult(boxes, np.ones(1), np.array([80], dtype=np.int64), COCO, IMAGE_SIZE)
    with pytest.raises(ValueError, match="confidences"):
        DetectionResult(boxes, np.ones(2), np.array([0], dtype=np.int64), COCO, IMAGE_SIZE)
    with pytest.raises(ValueError, match="positive"):
        ImageSize(width=0, height=1)


def make_xywh_result() -> DetectionResult:
    boxes: Boxes2D = Boxes2D.register(
        value=np.array([[10.0, 10.0, 20.0, 20.0], [0.0, 0.0, 100.0, 50.0], [50.0, 5.0, 10.0, 15.0]]),
        box2d_format=Box2DFormat.XYWH,
    )
    return DetectionResult(boxes, np.array([0.9, 0.8, 0.95]), np.array([0, 2, 3], dtype=np.int64), COCO, IMAGE_SIZE)


def test_boxes_keep_the_format_they_are_given() -> None:
    result: DetectionResult = make_xywh_result()
    assert result.box_format is Box2DFormat.XYWH
    np.testing.assert_allclose(result.xyxy, [[10, 10, 30, 30], [0, 0, 100, 50], [50, 5, 60, 20]])
    np.testing.assert_allclose(result.boxes.value[0], [10, 10, 20, 20])
    assert "xywh" in repr(result)


def test_selection_and_filters_keep_the_box_format() -> None:
    result: DetectionResult = make_xywh_result()
    for derived in (
        result.select(np.array([2, 0], dtype=np.int64)),
        result.filter_by_confidence(0.85),
        result.filter_by_class_names(["person", "motorcycle"]),
        result.sort_by_confidence(),
    ):
        assert derived.box_format is Box2DFormat.XYWH
    np.testing.assert_allclose(result.sort_by_confidence().boxes.value[0], [50, 5, 10, 15])
    detections: list[Detection] = list(result)
    assert detections[0].box.box_format is Box2DFormat.XYWH
    np.testing.assert_allclose(detections[0].box.value, [10, 10, 20, 20])


def test_xyxy_of_corner_boxes_is_not_copied() -> None:
    result: DetectionResult = make_result()
    assert np.shares_memory(result.xyxy, result.boxes.value)


def test_explicit_format_conversion() -> None:
    xywh: DetectionResult = make_xywh_result()
    xyxy: DetectionResult = xywh.with_box_format(Box2DFormat.XYXY)
    assert xyxy.box_format is Box2DFormat.XYXY
    np.testing.assert_allclose(xyxy.boxes.value, xywh.xyxy)
    assert xyxy.with_box_format(Box2DFormat.TLBR) is xyxy
    np.testing.assert_allclose(xywh.boxes.to_format(Box2DFormat.CXCYWH)[0], [20, 20, 20, 20])
    centers: DetectionResult = xywh.with_box_format(Box2DFormat.CXCYWH)
    assert centers.box_format is Box2DFormat.UVWH
    np.testing.assert_allclose(centers.xyxy, xywh.xyxy)


def test_empty_result_of_a_given_format() -> None:
    result: DetectionResult = DetectionResult.empty(COCO, IMAGE_SIZE, Box2DFormat.XYWH)
    assert result.box_format is Box2DFormat.XYWH
    assert result.xyxy.shape == (0, 4)
