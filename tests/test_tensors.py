import dataclasses

import numpy as np
import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from inference_engine import TensorRowGroups
from object_detection_format import Coco80Class, Objects365Class

from object_detection import DetectionBatch
from object_detection.results.tensors import PackedDetectionTensors, PaddedDetectionTensors

SIZES: tuple[ImageSize, ...] = (ImageSize(width=100, height=50), ImageSize(width=40, height=80))


def make_tensors() -> PaddedDetectionTensors:
    return PaddedDetectionTensors(
        boxes=Boxes2D(
            torch.tensor(
                [
                    [[10.0, 10.0, 30.0, 30.0], [0.0, 0.0, 100.0, 50.0], [1.0, 1.0, 2.0, 2.0]],
                    [[5.0, 5.0, 20.0, 60.0], [0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 4.0, 4.0]],
                ]
            ),
            Box2DFormat.XYXY,
        ),
        confidences=torch.tensor([[0.9, 0.8, 0.1], [0.7, 0.6, 0.2]]),
        class_indices=torch.tensor([[0, 2, 1], [3, 0, 0]]),
        is_valid=torch.tensor([[True, True, False], [True, False, False]]),
        image_sizes=SIZES,
        class_set=Coco80Class,
    )


def pack(tensors: PaddedDetectionTensors) -> PackedDetectionTensors:
    return tensors.pack(tensors.valid_rows())


def test_results_hold_the_valid_rows_of_every_image() -> None:
    results: DetectionBatch = make_tensors().to_batch()
    assert [len(result) for result in results] == [2, 1]
    assert [result.image_size for result in results] == list(SIZES)
    assert results[0].class_names == ("person", "car")
    np.testing.assert_allclose(results[0].confidences, [0.9, 0.8], rtol=1e-6)
    np.testing.assert_allclose(results[1].xyxy, [[5, 5, 20, 60]])
    assert results[0].boxes.box_format is Box2DFormat.XYXY
    assert results[0].confidences.dtype == np.float64


def test_results_keep_the_format_of_the_tensors() -> None:
    tensors: PaddedDetectionTensors = make_tensors()
    expected: DetectionBatch = tensors.to_batch()
    xywh: PaddedDetectionTensors = dataclasses.replace(tensors, boxes=tensors.boxes.with_format(Box2DFormat.XYWH))
    assert xywh.to_batch().boxes.box_format is Box2DFormat.XYWH
    np.testing.assert_allclose(xywh.to_batch().xyxy, expected.xyxy)
    centers: PaddedDetectionTensors = dataclasses.replace(tensors, boxes=tensors.boxes.with_format(Box2DFormat.CXCYWH))
    assert centers.to_batch().boxes.box_format is Box2DFormat.UVWH
    np.testing.assert_allclose(centers.to_batch().xyxy, expected.xyxy)


def test_batch_packs_the_valid_rows_in_one_transfer() -> None:
    tensors: PaddedDetectionTensors = make_tensors()
    batch: DetectionBatch = tensors.to_batch()
    assert batch.row_groups.offsets.tolist() == [0, 2, 3]
    assert batch.image_indices.tolist() == [0, 0, 1]
    np.testing.assert_allclose(batch.xyxy, [[10, 10, 30, 30], [0, 0, 100, 50], [5, 5, 20, 60]])
    packed: DetectionBatch = pack(tensors).to_batch()
    np.testing.assert_array_equal(packed.row_groups.offsets, batch.row_groups.offsets)
    np.testing.assert_allclose(packed.roi_boxes(), batch.roi_boxes())


def test_packed_detections_get_the_same_number_of_rows_per_image() -> None:
    packed: PackedDetectionTensors = pack(make_tensors())
    padded: PaddedDetectionTensors = PaddedDetectionTensors.from_packed(packed, 3)
    assert padded.is_valid.tolist() == [[True, True, False], [True, False, False]]
    np.testing.assert_array_equal(padded.to_batch().xyxy, packed.to_batch().xyxy)
    np.testing.assert_array_equal(padded.to_batch().confidences, packed.to_batch().confidences)
    assert padded.class_indices.tolist() == [[0, 2, 0], [3, 0, 0]]
    shortened: PaddedDetectionTensors = PaddedDetectionTensors.from_packed(packed, 1)
    assert shortened.is_valid.tolist() == [[True], [True]]
    np.testing.assert_allclose(shortened.confidences.numpy(), [[0.9], [0.7]])
    nothing: PaddedDetectionTensors = PaddedDetectionTensors.from_packed(
        packed.select(torch.zeros(0, dtype=torch.int64)), 2
    )
    assert nothing.boxes.value.shape == (2, 2, 4) and not nothing.is_valid.any()
    with pytest.raises(ValueError, match="rows_per_image"):
        PaddedDetectionTensors.from_packed(packed, 0)


def test_batch_of_images_without_detections() -> None:
    tensors: PaddedDetectionTensors = dataclasses.replace(make_tensors(), is_valid=torch.zeros(2, 3, dtype=torch.bool))
    batch: DetectionBatch = tensors.to_batch()
    assert batch.row_groups.offsets.tolist() == [0, 0, 0]
    assert [len(result) for result in batch] == [0, 0]
    assert len(pack(tensors).to_batch().confidences) == 0


def test_packed_rows_feed_roi_align() -> None:
    packed: PackedDetectionTensors = pack(make_tensors())
    assert len(packed) == 3
    assert packed.image_indices.tolist() == [0, 0, 1]
    assert packed.row_groups.counts.tolist() == [2, 1]
    roi_boxes: torch.Tensor = packed.roi_boxes()
    assert roi_boxes.shape == (3, 5)
    np.testing.assert_allclose(roi_boxes[2].numpy(), [1, 5, 5, 20, 60])
    np.testing.assert_allclose(packed.boxes.to_format(Box2DFormat.XYWH)[0].numpy(), [10, 10, 20, 20])


def test_rows_that_do_not_exist_are_refused() -> None:
    packed: PackedDetectionTensors = pack(make_tensors())
    for row in (-1, len(packed)):
        with pytest.raises(IndexError):
            packed.select(torch.tensor([row]))


def test_images_are_selected_and_joined() -> None:
    tensors: PaddedDetectionTensors = make_tensors()
    assert tensors.select_images([0, 1]) is tensors
    swapped: PaddedDetectionTensors = tensors.select_images([1, 0])
    assert swapped.image_sizes == (SIZES[1], SIZES[0])
    assert torch.equal(swapped.confidences[0], tensors.confidences[1])
    joined: PaddedDetectionTensors = PaddedDetectionTensors.concatenate([tensors, swapped])
    assert len(joined) == 4
    assert PaddedDetectionTensors.concatenate([tensors]) is tensors
    with pytest.raises(IndexError):
        tensors.select_images([2])
    with pytest.raises(ValueError, match="at least one"):
        PaddedDetectionTensors.concatenate([])
    with pytest.raises(ValueError, match="share"):
        PaddedDetectionTensors.concatenate([tensors, dataclasses.replace(tensors, class_set=Objects365Class)])
    xywh: PaddedDetectionTensors = dataclasses.replace(tensors, boxes=tensors.boxes.with_format(Box2DFormat.XYWH))
    converted: PaddedDetectionTensors = PaddedDetectionTensors.concatenate([tensors, xywh])
    assert converted.boxes.box_format is Box2DFormat.XYXY
    np.testing.assert_allclose(converted.boxes.value[2:], tensors.boxes.value)


def test_packed_batches_are_joined_in_order() -> None:
    tensors: PaddedDetectionTensors = make_tensors()
    packed: PackedDetectionTensors = pack(tensors)
    empty: PackedDetectionTensors = packed.select(torch.zeros(0, dtype=torch.int64))
    xywh: PackedDetectionTensors = dataclasses.replace(packed, boxes=packed.boxes.with_format(Box2DFormat.XYWH))
    joined: PackedDetectionTensors = PackedDetectionTensors.concatenate([packed, empty, xywh])
    assert joined.image_indices.tolist() == [0, 0, 1, 4, 4, 5]
    assert joined.image_sizes == SIZES * 3
    assert joined.boxes.box_format is Box2DFormat.XYXY
    np.testing.assert_allclose(joined.boxes.value, packed.boxes.value.repeat(2, 1))
    assert torch.equal(joined.confidences, packed.confidences.repeat(2))
    assert torch.equal(joined.class_indices, packed.class_indices.repeat(2))
    assert PackedDetectionTensors.concatenate([packed]) is packed
    with pytest.raises(ValueError, match="at least one"):
        PackedDetectionTensors.concatenate([])
    with pytest.raises(ValueError, match="share"):
        PackedDetectionTensors.concatenate([packed, dataclasses.replace(packed, class_set=Objects365Class)])


def test_moving_to_the_device_it_is_on_copies_nothing() -> None:
    tensors: PaddedDetectionTensors = make_tensors()
    assert tensors.device == torch.device("cpu")
    assert tensors.to("cpu") is tensors


def test_shapes_dtypes_and_sizes_are_validated() -> None:
    tensors: PaddedDetectionTensors = make_tensors()
    with pytest.raises(ValueError, match="boxes"):
        dataclasses.replace(tensors, boxes=Boxes2D(torch.zeros(2, 3, 5), Box2DFormat.XYXY))
    with pytest.raises(ValueError, match="floating-point"):
        dataclasses.replace(tensors, boxes=Boxes2D(torch.zeros(2, 3, 4, dtype=torch.int64), Box2DFormat.XYXY))
    with pytest.raises(ValueError, match="confidences"):
        dataclasses.replace(tensors, confidences=torch.zeros(2, 4))
    with pytest.raises(ValueError, match="class_indices must be torch.int64"):
        dataclasses.replace(tensors, class_indices=torch.zeros(2, 3, dtype=torch.int32))
    with pytest.raises(ValueError, match="is_valid"):
        dataclasses.replace(tensors, is_valid=torch.ones(2, 3))
    with pytest.raises(ValueError, match="image sizes"):
        dataclasses.replace(tensors, image_sizes=SIZES[:1])
    packed: PackedDetectionTensors = pack(tensors)
    with pytest.raises(ValueError, match="row_groups must divide 3 detections among 2 images. got 4 among 2"):
        dataclasses.replace(packed, row_groups=TensorRowGroups.from_counts(torch.tensor([2, 2]), 4))
    with pytest.raises(ValueError, match="row_groups must divide 3 detections among 1 images"):
        dataclasses.replace(packed, image_sizes=SIZES[:1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_results_round_trip_through_cuda() -> None:
    tensors: PaddedDetectionTensors = make_tensors()
    on_gpu: PaddedDetectionTensors = tensors.to("cuda")
    assert on_gpu.device.type == "cuda"
    assert pack(on_gpu).device.type == "cuda"
    for result, expected in zip(on_gpu.to_batch(), tensors.to_batch(), strict=True):
        np.testing.assert_allclose(result.xyxy, expected.xyxy)
        np.testing.assert_allclose(result.confidences, expected.confidences)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_batches_come_back_unchanged_from_mps(dtype: torch.dtype) -> None:
    tensors: PaddedDetectionTensors = make_tensors()
    tensors = dataclasses.replace(
        tensors,
        boxes=Boxes2D((tensors.boxes.value / 3).to(dtype), tensors.boxes.box_format),
        confidences=tensors.confidences.to(dtype),
    )
    on_gpu: PaddedDetectionTensors = tensors.to("mps")
    assert pack(on_gpu).device.type == "mps"
    expected: DetectionBatch = tensors.to_batch()
    for batch in (on_gpu.to_batch(), pack(on_gpu).to_batch()):
        np.testing.assert_array_equal(batch.boxes.value, expected.boxes.value)
        np.testing.assert_array_equal(batch.confidences, expected.confidences)
        np.testing.assert_array_equal(batch.class_indices, expected.class_indices)
        np.testing.assert_array_equal(batch.row_groups.offsets, expected.row_groups.offsets)


def test_a_mask_or_negative_rows_are_not_packed() -> None:
    tensors: PaddedDetectionTensors = make_tensors()
    with pytest.raises(TypeError):
        tensors.pack(tensors.is_valid.flatten())
    with pytest.raises(IndexError):
        tensors.pack(torch.tensor([-1]))


def test_parts_with_fewer_rows_per_image_are_joined() -> None:
    tensors: PaddedDetectionTensors = make_tensors()
    short: PaddedDetectionTensors = dataclasses.replace(
        tensors,
        boxes=Boxes2D(tensors.boxes.value[:, :1], Box2DFormat.XYXY),
        confidences=tensors.confidences[:, :1],
        class_indices=tensors.class_indices[:, :1],
        is_valid=tensors.is_valid[:, :1],
    )
    for parts in ([short, tensors], [tensors, short]):
        joined: PaddedDetectionTensors = PaddedDetectionTensors.concatenate(parts)
        assert joined.is_valid.shape == (4, 3)
        batch: DetectionBatch = joined.to_batch()
        expected: DetectionBatch = DetectionBatch.concatenate([part.to_batch() for part in parts])
        assert batch.row_groups.offsets.tolist() == expected.row_groups.offsets.tolist()
        np.testing.assert_array_equal(batch.xyxy, expected.xyxy)
        np.testing.assert_array_equal(batch.confidences, expected.confidences)
        np.testing.assert_array_equal(batch.class_indices, expected.class_indices)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_moving_to_a_device_named_without_its_index_copies_nothing() -> None:
    tensors: PaddedDetectionTensors = make_tensors().to("mps")
    assert tensors.to("mps") is tensors


def test_packed_images_that_do_not_exist_are_refused() -> None:
    packed: PackedDetectionTensors = pack(make_tensors())
    for image in (-1, len(SIZES)):
        with pytest.raises(IndexError, match="image indices"):
            packed.select_images([image])
