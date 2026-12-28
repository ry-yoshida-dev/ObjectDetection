"""An embedding and keypoints per detection stay with their box through every operation that drops or reorders rows."""

from collections.abc import Callable

import numpy as np
import pytest
import torch
from array_type import Float64Array, Int64Array
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from object_detection_format import Coco80Class

from object_detection import DetectionBatch
from object_detection.results.tensors import PackedDetectionTensors, PaddedDetectionTensors

IMAGE_COUNT: int = 4
CANDIDATE_COUNT: int = 40
SIZES: tuple[ImageSize, ...] = tuple(ImageSize(width=100 + image, height=80) for image in range(IMAGE_COUNT))
DEVICES: list[object] = [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
]


def embeddings_of(xyxy: torch.Tensor) -> torch.Tensor:
    """Give an embedding (..., 8) that names its box."""
    return torch.cat([xyxy, xyxy * 2], dim=-1)


def keypoints_of(xyxy: torch.Tensor) -> torch.Tensor:
    """Give keypoints (..., 2, 3), the two corners of the box with a confidence."""
    corners: torch.Tensor = xyxy.reshape(*xyxy.shape[:-1], 2, 2)
    return torch.cat([corners, corners[..., :1] / 100], dim=-1)


def make_candidates(device: str) -> PaddedDetectionTensors:
    generator: torch.Generator = torch.Generator().manual_seed(0)
    shape: tuple[int, int] = (IMAGE_COUNT, CANDIDATE_COUNT)
    corners: torch.Tensor = torch.rand(*shape, 2, generator=generator) * 40
    extents: torch.Tensor = torch.rand(*shape, 2, generator=generator) * 30 + 10
    is_valid: torch.Tensor = torch.rand(shape, generator=generator) > 0.3
    is_valid[1] = False
    return PaddedDetectionTensors(
        boxes=Boxes2D(torch.cat([corners, corners + extents], dim=-1), Box2DFormat.XYXY),
        confidences=torch.rand(shape, generator=generator),
        class_indices=torch.randint(0, 3, shape, generator=generator),
        class_set=Coco80Class,
        image_sizes=SIZES,
        is_valid=is_valid,
    ).to(device)


def assert_aligned(xyxy: torch.Tensor, embeddings: torch.Tensor, keypoints: torch.Tensor) -> None:
    assert len(xyxy) > 0
    assert torch.equal(embeddings, embeddings_of(xyxy))
    assert torch.equal(keypoints, keypoints_of(xyxy))


@pytest.mark.parametrize("device", DEVICES)
def test_tensors_follow_the_rows(device: str) -> None:
    candidates: PaddedDetectionTensors = make_candidates(device)
    padded_embeddings: torch.Tensor = embeddings_of(candidates.boxes.value)
    padded_keypoints: torch.Tensor = keypoints_of(candidates.boxes.value)
    images: list[int] = [2, 0, 1, 3]
    candidates = candidates.select_images(images)
    padded_embeddings, padded_keypoints = padded_embeddings[images], padded_keypoints[images]
    rows: torch.Tensor = candidates.valid_rows()
    detections: PackedDetectionTensors = candidates.pack(rows)
    embeddings: torch.Tensor = padded_embeddings.flatten(0, 1)[rows]
    keypoints: torch.Tensor = padded_keypoints.flatten(0, 1)[rows]
    assert_aligned(detections.boxes.value, embeddings, keypoints)
    operations: list[Callable[[PackedDetectionTensors], torch.Tensor]] = [
        lambda current: current.rows_with_confidence(0.2),
        lambda current: current.rows_of_classes(["person", "car"]),
        lambda current: current.rows_by_confidence(),
        lambda current: current.rows_after_suppression(0.5),
    ]
    for operation in operations:
        rows = operation(detections)
        assert rows.device.type == device
        detections, embeddings, keypoints = detections.select(rows), embeddings[rows], keypoints[rows]
        assert_aligned(detections.boxes.value, embeddings, keypoints)
    rows, detections = detections.select_images([3, 0, 3])
    embeddings, keypoints = embeddings[rows], keypoints[rows]
    assert_aligned(detections.boxes.value, embeddings, keypoints)
    assert detections.image_sizes == (SIZES[3], SIZES[2], SIZES[3])
    assert detections.row_groups.group_count == 3
    batch: DetectionBatch = detections.to_batch()
    np.testing.assert_array_equal(batch.boxes.value, detections.boxes.value.cpu().numpy())


def test_arrays_follow_the_rows() -> None:
    candidates: PaddedDetectionTensors = make_candidates("cpu")
    detections: DetectionBatch = candidates.to_batch()
    embeddings: Float64Array = embeddings_of(torch.tensor(detections.xyxy)).numpy()
    keypoints: Float64Array = keypoints_of(torch.tensor(detections.xyxy)).numpy()
    operations: list[Callable[[DetectionBatch], Int64Array]] = [
        lambda current: current.rows_with_confidence(0.2),
        lambda current: current.rows_of_classes(["person", "car"]),
        lambda current: current.rows_by_confidence(),
        lambda current: current.rows_after_suppression(0.5),
    ]
    for operation in operations:
        rows: Int64Array = operation(detections)
        detections, embeddings, keypoints = detections.select(rows), embeddings[rows], keypoints[rows]
        assert_aligned(torch.tensor(detections.xyxy), torch.tensor(embeddings), torch.tensor(keypoints))
    rows, detections = detections.select_images([3, 0, 3])
    embeddings, keypoints = embeddings[rows], keypoints[rows]
    assert_aligned(torch.tensor(detections.xyxy), torch.tensor(embeddings), torch.tensor(keypoints))
    # One image is a view of its rows in every array.
    image_rows: slice = detections.row_groups.rows_of(1)
    assert_aligned(
        torch.tensor(detections[1].xyxy), torch.tensor(embeddings[image_rows]), torch.tensor(keypoints[image_rows])
    )


@pytest.mark.parametrize("device", DEVICES)
def test_both_forms_choose_the_same_rows(device: str) -> None:
    candidates: PaddedDetectionTensors = make_candidates(device)
    tensors: PackedDetectionTensors = candidates.pack(candidates.valid_rows())
    batch: DetectionBatch = candidates.to_batch()
    pairs: list[tuple[torch.Tensor, Int64Array]] = [
        (tensors.rows_with_confidence(0.5), batch.rows_with_confidence(0.5)),
        (tensors.rows_of_classes(["bicycle"]), batch.rows_of_classes(["bicycle"])),
        (tensors.rows_by_confidence(), batch.rows_by_confidence()),
        (tensors.rows_after_suppression(0.4), batch.rows_after_suppression(0.4)),
        (
            tensors.rows_after_suppression(0.4, is_class_agnostic=True),
            batch.rows_after_suppression(0.4, is_class_agnostic=True),
        ),
        (tensors.select_images([3, 0])[0], batch.select_images([3, 0])[0]),
    ]
    for tensor_rows, array_rows in pairs:
        assert 0 < len(array_rows)
        assert tensor_rows.tolist() == array_rows.tolist()


def test_rows_that_would_misalign_are_rejected() -> None:
    candidates: PaddedDetectionTensors = make_candidates("cpu")
    tensors: PackedDetectionTensors = candidates.pack(candidates.valid_rows())
    with pytest.raises(ValueError, match="non-decreasing"):
        tensors.select(torch.tensor([len(tensors) - 1, 0]))
    with pytest.raises(TypeError, match="nonzero"):
        tensors.select(tensors.confidences > 0.5)
    with pytest.raises(IndexError):
        tensors.select_images([IMAGE_COUNT])
