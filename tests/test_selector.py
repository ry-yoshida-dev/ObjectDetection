import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from object_detection_format import Coco80Class

from object_detection import PostProcessing
from object_detection.postprocessing import DetectionSelector
from object_detection.results.tensors import PaddedDetectionTensors

SIZE: ImageSize = ImageSize(width=640, height=640)
type Row = tuple[tuple[float, float, float, float], float, int]
"""Box as (x1, y1, x2, y2), confidence and class index of one candidate."""


def select(
    images: list[list[Row]], *, max_detections: int = 10, is_class_agnostic: bool = False
) -> list[list[tuple[float, ...]]]:
    """Select among as many candidates of every image, and list the boxes kept of each."""
    candidates: PaddedDetectionTensors = PaddedDetectionTensors(
        boxes=Boxes2D(torch.tensor([[box for box, _, _ in rows] for rows in images]), Box2DFormat.XYXY),
        confidences=torch.tensor([[confidence for _, confidence, _ in rows] for rows in images]),
        class_indices=torch.tensor([[class_index for _, _, class_index in rows] for rows in images]),
        class_set=Coco80Class,
        image_sizes=(SIZE,) * len(images),
        is_valid=torch.ones(len(images), len(images[0]), dtype=torch.bool),
    )
    selected: PaddedDetectionTensors = DetectionSelector(
        nms_iou_threshold=0.45, is_nms_class_agnostic=is_class_agnostic
    ).select(candidates, PostProcessing(confidence_threshold=0.3, max_detections=max_detections), None)
    assert selected.confidences.shape == (len(images), min(max_detections, len(images[0])))
    return [[tuple(box) for box in result.xyxy.tolist()] for result in selected.to_batch()]


def test_boxes_over_the_edge_do_not_suppress_those_of_another_image() -> None:
    corner: Row = ((590.0, 590.0, 640.0, 640.0), 0.9, 0)
    over_the_edge: Row = ((-50.0, -50.0, 10.0, 10.0), 0.8, 0)
    alone: list[list[tuple[float, ...]]] = select([[over_the_edge]], is_class_agnostic=True)
    assert alone == [[(0.0, 0.0, 10.0, 10.0)]]
    assert select([[corner], [over_the_edge]], is_class_agnostic=True)[1] == alone[0]


def test_boxes_over_the_edge_do_not_suppress_those_of_another_class() -> None:
    corner: Row = ((590.0, 590.0, 640.0, 640.0), 0.9, 0)
    over_the_edge: Row = ((-50.0, -50.0, 10.0, 10.0), 0.8, 1)
    assert len(select([[corner, over_the_edge]])[0]) == 2


def test_boxes_outside_the_image_take_no_place() -> None:
    outside: Row = ((-60.0, 0.0, -10.0, 50.0), 0.9, 0)
    inside: Row = ((10.0, 10.0, 50.0, 50.0), 0.8, 0)
    assert select([[outside, inside]], max_detections=1) == [[(10.0, 10.0, 50.0, 50.0)]]


def test_boxes_outside_the_image_suppress_nothing() -> None:
    outside: Row = ((-60.0, 0.0, -1.0, 50.0), 0.9, 0)
    visible: Row = ((-60.0, 0.0, 20.0, 50.0), 0.8, 0)
    assert select([[outside, visible]]) == [[(0.0, 0.0, 20.0, 50.0)]]


def test_the_threshold_must_be_an_iou() -> None:
    with pytest.raises(ValueError, match="nms_iou_threshold"):
        DetectionSelector(nms_iou_threshold=1.5)


def test_rows_are_bounded_by_the_candidates() -> None:
    # A row for each of max_detections would need more memory than any machine has.
    row: Row = ((0.0, 0.0, 10.0, 10.0), 0.9, 0)
    assert select([[row]], max_detections=10**15) == [[(0.0, 0.0, 10.0, 10.0)]]
