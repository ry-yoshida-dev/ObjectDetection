import numpy as np
import pytest
from array_type import Float64Array
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from object_detection_format import Coco80Class, Coco90Class

from object_detection import Detection, DetectionBatch, DetectionResult

IMAGE_SIZE: ImageSize = ImageSize(width=100, height=50)


def make_result(box_format: Box2DFormat = Box2DFormat.XYXY) -> DetectionResult:
    boxes: Float64Array = np.array([[10.0, 10.0, 30.0, 30.0], [0.0, 0.0, 100.0, 50.0], [50.0, 5.0, 60.0, 20.0]])
    return DetectionResult(
        boxes=Boxes2D(boxes, Box2DFormat.XYXY).with_format(box_format),
        confidences=np.array([0.9, 0.8, 0.95]),
        class_indices=np.array([0, 2, 3], dtype=np.int64),
        class_set=Coco80Class,
        image_size=IMAGE_SIZE,
    )


def test_classes_are_exposed_by_name_index_and_dataset_id() -> None:
    result: DetectionResult = make_result()
    assert result.class_names == ("person", "car", "motorcycle")
    assert result.category_ids.tolist() == [1, 3, 4]
    detections: list[Detection] = list(result)
    assert detections[2].class_index == Coco80Class.MOTORCYCLE
    assert detections[2].category_id == Coco90Class.MOTORCYCLE
    assert detections[2].class_name == "motorcycle"
    assert detections[0].confidence == pytest.approx(0.9)
    np.testing.assert_allclose(detections[0].box.value, [10, 10, 30, 30])


def test_filters_and_sorting() -> None:
    result: DetectionResult = make_result()
    motorcycles: DetectionResult = result.select(result.rows_of_classes(["person", "motorbike"]))
    assert motorcycles.class_names == ("person", "motorcycle")
    assert result.rows_with_confidence(0.85).tolist() == [0, 2]
    assert result.rows_with_confidence(0.9).tolist() == [0, 2]
    assert result.select(result.rows_by_confidence()).confidences.tolist() == pytest.approx([0.95, 0.9, 0.8])
    assert result.select(result.confidences < 0.9).class_names == ("car",)
    with pytest.raises(KeyError):
        result.rows_of_classes(["unicorn"])


def test_result_of_an_image_without_detections() -> None:
    result: DetectionResult = DetectionBatch.empty(Coco80Class, (IMAGE_SIZE,), Box2DFormat.XYWH)[0]
    assert len(result) == 0
    assert result.boxes.box_format is Box2DFormat.XYWH
    assert result.xyxy.shape == (0, 4)
    assert result.class_names == ()
    assert list(result) == []


def test_validation() -> None:
    boxes: Boxes2D[Float64Array] = Boxes2D(np.array([[0.0, 0.0, 1.0, 1.0]]), Box2DFormat.XYXY)
    with pytest.raises(ValueError, match="class_indices must be in"):
        DetectionResult(boxes, np.ones(1), np.array([80], dtype=np.int64), Coco80Class, IMAGE_SIZE)
    with pytest.raises(ValueError, match="confidences"):
        DetectionResult(boxes, np.ones(2), np.array([0], dtype=np.int64), Coco80Class, IMAGE_SIZE)
    with pytest.raises(ValueError, match="class_indices must have shape"):
        DetectionResult(boxes, np.ones(1), np.array([0, 0], dtype=np.int64), Coco80Class, IMAGE_SIZE)
    with pytest.raises(ValueError, match="boxes must have shape"):
        DetectionResult(
            Boxes2D(np.zeros((1, 1, 4)), Box2DFormat.XYXY),
            np.ones(1),
            np.array([0], dtype=np.int64),
            Coco80Class,
            IMAGE_SIZE,
        )
    with pytest.raises(ValueError, match="positive"):
        ImageSize(width=0, height=1)


def test_boxes_keep_the_format_they_are_given() -> None:
    result: DetectionResult = make_result(Box2DFormat.XYWH)
    assert result.boxes.box_format is Box2DFormat.XYWH
    np.testing.assert_allclose(result.xyxy, [[10, 10, 30, 30], [0, 0, 100, 50], [50, 5, 60, 20]])
    np.testing.assert_allclose(result.boxes.value[0], [10, 10, 20, 20])
    assert "xywh" in repr(result)


def test_selection_keeps_the_box_format() -> None:
    result: DetectionResult = make_result(Box2DFormat.XYWH)
    for rows in (
        np.array([2, 0], dtype=np.int64),
        result.rows_with_confidence(0.85),
        result.rows_of_classes(["person", "motorcycle"]),
        result.rows_by_confidence(),
        result.rows_after_suppression(0.5),
    ):
        assert result.select(rows).boxes.box_format is Box2DFormat.XYWH
        np.testing.assert_array_equal(result.select(rows).boxes.value, result.boxes.value[rows])
    np.testing.assert_allclose(result.select(result.rows_by_confidence()).boxes.value[0], [50, 5, 10, 15])
    detections: list[Detection] = list(result)
    assert detections[0].box.box_format is Box2DFormat.XYWH
    np.testing.assert_allclose(detections[0].box.value, [10, 10, 20, 20])


def test_xyxy_of_corner_boxes_is_not_copied() -> None:
    result: DetectionResult = make_result()
    assert np.shares_memory(result.xyxy, result.boxes.value)


def test_explicit_format_conversion() -> None:
    xywh: DetectionResult = make_result(Box2DFormat.XYWH)
    xyxy: DetectionResult = xywh.with_box_format(Box2DFormat.XYXY)
    assert xyxy.boxes.box_format is Box2DFormat.XYXY
    np.testing.assert_allclose(xyxy.boxes.value, xywh.xyxy)
    assert xyxy.with_box_format(Box2DFormat.TLBR) is xyxy
    np.testing.assert_allclose(xywh.boxes.to_format(Box2DFormat.CXCYWH)[0], [20, 20, 20, 20])
    centers: DetectionResult = xywh.with_box_format(Box2DFormat.CXCYWH)
    assert centers.boxes.box_format is Box2DFormat.UVWH
    np.testing.assert_allclose(centers.xyxy, xywh.xyxy)
