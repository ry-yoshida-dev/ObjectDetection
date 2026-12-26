import dataclasses

import numpy as np
import pytest
import torch
from geometry import Box2DFormat

from object_detection import DatasetLabelSet, DetectionBatch, DetectionResult, ImageSize, LabelSet
from object_detection.tensor_result import DetectionTensors, PackedDetectionTensors

COCO: LabelSet = DatasetLabelSet.COCO.label_set
SIZES: tuple[ImageSize, ...] = (ImageSize(width=100, height=50), ImageSize(width=40, height=80))


def make_tensors() -> DetectionTensors:
    return DetectionTensors(
        boxes=torch.tensor(
            [
                [[10.0, 10.0, 30.0, 30.0], [0.0, 0.0, 100.0, 50.0], [1.0, 1.0, 2.0, 2.0]],
                [[5.0, 5.0, 20.0, 60.0], [0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 4.0, 4.0]],
            ]
        ),
        box_format=Box2DFormat.XYXY,
        confidences=torch.tensor([[0.9, 0.8, 0.1], [0.7, 0.6, 0.2]]),
        class_indices=torch.tensor([[0, 2, 1], [3, 0, 0]]),
        is_valid=torch.tensor([[True, True, False], [True, False, False]]),
        image_sizes=SIZES,
        label_set=COCO,
    )


def test_results_hold_the_valid_rows_of_every_image() -> None:
    results: list[DetectionResult] = make_tensors().to_results()
    assert [len(result) for result in results] == [2, 1]
    assert [result.image_size for result in results] == list(SIZES)
    assert results[0].class_names == ("person", "car")
    np.testing.assert_allclose(results[0].confidences, [0.9, 0.8], rtol=1e-6)
    np.testing.assert_allclose(results[1].xyxy, [[5, 5, 20, 60]])
    assert results[0].box_format is Box2DFormat.XYXY
    assert results[0].confidences.dtype == np.float64


def test_results_keep_the_format_of_the_tensors() -> None:
    tensors: DetectionTensors = make_tensors()
    xywh: DetectionTensors = dataclasses.replace(
        tensors, boxes=tensors.boxes_in(Box2DFormat.XYWH), box_format=Box2DFormat.XYWH
    )
    assert xywh.to_results()[0].box_format is Box2DFormat.XYWH
    np.testing.assert_allclose(xywh.to_results()[0].xyxy, tensors.to_results()[0].xyxy)
    centers: DetectionTensors = dataclasses.replace(
        tensors, boxes=tensors.boxes_in(Box2DFormat.CXCYWH), box_format=Box2DFormat.CXCYWH
    )
    assert centers.to_results()[0].box_format is Box2DFormat.UVWH
    np.testing.assert_allclose(centers.to_results()[0].xyxy, tensors.to_results()[0].xyxy)


def test_batch_packs_the_valid_rows_in_one_transfer() -> None:
    tensors: DetectionTensors = make_tensors()
    batch: DetectionBatch = tensors.to_batch()
    assert batch.offsets.tolist() == [0, 2, 3]
    assert batch.image_indices.tolist() == [0, 0, 1]
    np.testing.assert_allclose(batch.xyxy, [[10, 10, 30, 30], [0, 0, 100, 50], [5, 5, 20, 60]])
    packed: DetectionBatch = tensors.packed().to_batch()
    np.testing.assert_array_equal(packed.offsets, batch.offsets)
    np.testing.assert_allclose(packed.roi_boxes(), batch.roi_boxes())


def test_batch_of_images_without_detections() -> None:
    tensors: DetectionTensors = dataclasses.replace(make_tensors(), is_valid=torch.zeros(2, 3, dtype=torch.bool))
    batch: DetectionBatch = tensors.to_batch()
    assert batch.offsets.tolist() == [0, 0, 0]
    assert [len(result) for result in batch] == [0, 0]
    assert tensors.packed().to_batch().detection_count == 0


def test_packed_rows_feed_roi_align() -> None:
    packed: PackedDetectionTensors = make_tensors().packed()
    assert len(packed) == 3
    assert packed.image_indices.tolist() == [0, 0, 1]
    assert packed.counts().tolist() == [2, 1]
    roi_boxes: torch.Tensor = packed.roi_boxes()
    assert roi_boxes.shape == (3, 5)
    np.testing.assert_allclose(roi_boxes[2].numpy(), [1, 5, 5, 20, 60])
    np.testing.assert_allclose(packed.boxes_in(Box2DFormat.XYWH)[0].numpy(), [10, 10, 20, 20])


def test_images_are_selected_and_joined() -> None:
    tensors: DetectionTensors = make_tensors()
    assert tensors.select_images([0, 1]) is tensors
    swapped: DetectionTensors = tensors.select_images([1, 0])
    assert swapped.image_sizes == (SIZES[1], SIZES[0])
    assert torch.equal(swapped.confidences[0], tensors.confidences[1])
    joined: DetectionTensors = DetectionTensors.concatenate([tensors, swapped])
    assert len(joined) == 4
    assert DetectionTensors.concatenate([tensors]) is tensors
    with pytest.raises(IndexError):
        tensors.select_images([2])
    with pytest.raises(ValueError, match="at least one"):
        DetectionTensors.concatenate([])
    with pytest.raises(ValueError, match="share"):
        DetectionTensors.concatenate([tensors, dataclasses.replace(tensors, box_format=Box2DFormat.XYWH)])


def test_moving_to_the_device_it_is_on_copies_nothing() -> None:
    tensors: DetectionTensors = make_tensors()
    assert tensors.device == torch.device("cpu")
    assert tensors.to("cpu") is tensors
    assert tensors.shape == (2, 3, 4)


def test_shapes_dtypes_and_sizes_are_validated() -> None:
    tensors: DetectionTensors = make_tensors()
    with pytest.raises(ValueError, match="boxes"):
        dataclasses.replace(tensors, boxes=torch.zeros(2, 3, 5))
    with pytest.raises(ValueError, match="confidences"):
        dataclasses.replace(tensors, confidences=torch.zeros(2, 4))
    with pytest.raises(ValueError, match="class_indices must be torch.int64"):
        dataclasses.replace(tensors, class_indices=torch.zeros(2, 3, dtype=torch.int32))
    with pytest.raises(ValueError, match="is_valid"):
        dataclasses.replace(tensors, is_valid=torch.ones(2, 3))
    with pytest.raises(ValueError, match="image sizes"):
        dataclasses.replace(tensors, image_sizes=SIZES[:1])
    with pytest.raises(ValueError, match="image_indices"):
        PackedDetectionTensors(
            boxes=torch.zeros(2, 4),
            box_format=Box2DFormat.XYXY,
            confidences=torch.zeros(2),
            class_indices=torch.zeros(2, dtype=torch.int64),
            image_indices=torch.zeros(3, dtype=torch.int64),
            image_sizes=SIZES,
            label_set=COCO,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_results_round_trip_through_cuda() -> None:
    tensors: DetectionTensors = make_tensors()
    on_gpu: DetectionTensors = tensors.to("cuda")
    assert on_gpu.device.type == "cuda"
    assert on_gpu.packed().device.type == "cuda"
    for result, expected in zip(on_gpu.to_results(), tensors.to_results(), strict=True):
        np.testing.assert_allclose(result.xyxy, expected.xyxy)
        np.testing.assert_allclose(result.confidences, expected.confidences)
