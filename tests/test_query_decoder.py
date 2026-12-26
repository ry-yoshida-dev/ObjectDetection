from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from conftest import load_id2label
from geometry import Box2DFormat
from torchvision.ops import batched_nms
from transformers import DetrImageProcessor, RTDetrImageProcessor

from object_detection import CheckpointLabelMap, DatasetLabelSet, DetectionResult, ImageSize, LabelSet, PostProcessing
from object_detection.backends.detr import ClassScoring, QueryDecoder
from object_detection.tensor_result import DetectionTensors

COCO: LabelSet = DatasetLabelSet.COCO.label_set
IMAGE_SIZES: list[ImageSize] = [ImageSize(width=640, height=480), ImageSize(width=300, height=500)]
QUERY_COUNT: int = 30


def contiguous_map() -> CheckpointLabelMap:
    return CheckpointLabelMap.for_dataset(load_id2label("contiguous_coco_darknet_names"), COCO)


def category_id_map() -> CheckpointLabelMap:
    return CheckpointLabelMap.for_dataset(load_id2label("category_id_coco_placeholders"), COCO)


def random_outputs(logit_count: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    logits: torch.Tensor = torch.randn(len(IMAGE_SIZES), QUERY_COUNT, logit_count, generator=generator) * 3
    centers: torch.Tensor = torch.rand(len(IMAGE_SIZES), QUERY_COUNT, 2, generator=generator) * 0.6 + 0.2
    sizes: torch.Tensor = torch.rand(len(IMAGE_SIZES), QUERY_COUNT, 2, generator=generator) * 0.3 + 0.05
    return logits, torch.cat([centers, sizes], dim=-1)


def target_sizes() -> list[tuple[int, int]]:
    return [(size.height, size.width) for size in IMAGE_SIZES]


def test_sigmoid_decoding_matches_the_reference_post_processing() -> None:
    logits, boxes = random_outputs(80)
    decoder: QueryDecoder = QueryDecoder(ClassScoring.SIGMOID, contiguous_map())
    results: list[DetectionResult] = decoder.decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0, max_detections=QUERY_COUNT), None
    )
    references: list[dict[str, torch.Tensor]] = cast(
        "list[dict[str, torch.Tensor]]",
        RTDetrImageProcessor().post_process_object_detection(
            SimpleNamespace(logits=logits, pred_boxes=boxes), threshold=-1.0, target_sizes=target_sizes()
        ),
    )
    for result, reference, size in zip(results, references, IMAGE_SIZES, strict=True):
        clipped: torch.Tensor = reference["boxes"].clone()
        clipped[:, 0::2] = clipped[:, 0::2].clamp(0, size.width)
        clipped[:, 1::2] = clipped[:, 1::2].clamp(0, size.height)
        np.testing.assert_allclose(result.confidences, reference["scores"].numpy(), rtol=1e-6)
        np.testing.assert_array_equal(result.class_indices, reference["labels"].numpy())
        np.testing.assert_allclose(result.xyxy, clipped.numpy(), rtol=1e-5, atol=1e-3)


def test_softmax_decoding_matches_the_reference_post_processing_by_category_id() -> None:
    label_map: CheckpointLabelMap = category_id_map()
    logits, boxes = random_outputs(92)
    placeholder_columns: torch.Tensor = torch.from_numpy(
        np.flatnonzero(label_map.column_indices == CheckpointLabelMap.PLACEHOLDER)
    )
    logits[..., placeholder_columns] = -100.0
    decoder: QueryDecoder = QueryDecoder(ClassScoring.SOFTMAX_WITH_NO_OBJECT, label_map)
    results: list[DetectionResult] = decoder.decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0, max_detections=QUERY_COUNT), None
    )
    references: list[dict[str, torch.Tensor]] = cast(
        "list[dict[str, torch.Tensor]]",
        DetrImageProcessor().post_process_object_detection(
            SimpleNamespace(logits=logits, pred_boxes=boxes), threshold=-1.0, target_sizes=target_sizes()
        ),
    )
    for result, reference in zip(results, references, strict=True):
        order: torch.Tensor = reference["scores"].argsort(descending=True, stable=True)
        np.testing.assert_allclose(result.confidences, reference["scores"][order].numpy(), rtol=1e-6)
        np.testing.assert_array_equal(result.category_ids, reference["labels"][order].numpy())


def test_placeholder_columns_never_become_detections() -> None:
    label_map: CheckpointLabelMap = category_id_map()
    logits, boxes = random_outputs(91)
    logits[..., 0] = 50.0
    logits[..., 12] = 50.0
    decoder: QueryDecoder = QueryDecoder(ClassScoring.SIGMOID, label_map)
    for result in decoder.decode(logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0), None):
        assert len(result) == 100
        assert result.category_ids.min() >= 1
        assert 12 not in result.category_ids.tolist()


def test_class_filter_ranks_only_the_requested_classes() -> None:
    logits, boxes = random_outputs(80)
    decoder: QueryDecoder = QueryDecoder(ClassScoring.SIGMOID, contiguous_map())
    post_processing: PostProcessing = PostProcessing(confidence_threshold=0.0, max_detections=5)
    every_class: list[DetectionResult] = decoder.decode(logits, boxes, IMAGE_SIZES, post_processing, None)
    people: list[DetectionResult] = decoder.decode(
        logits, boxes, IMAGE_SIZES, post_processing, COCO.indices_of(["person"])
    )
    for result, unfiltered in zip(people, every_class, strict=True):
        assert result.class_names == ("person",) * 5
        expected: np.ndarray[tuple[int], np.dtype[np.float32]] = np.sort(
            torch.sigmoid(logits[IMAGE_SIZES.index(result.image_size), :, 0]).numpy()
        )[::-1][:5]
        np.testing.assert_allclose(result.confidences, expected, rtol=1e-6)
        assert result.confidences.max() <= unfiltered.confidences.max()


def test_threshold_and_maximum_number_of_detections() -> None:
    logits, boxes = random_outputs(80)
    decoder: QueryDecoder = QueryDecoder(ClassScoring.SIGMOID, contiguous_map())
    for result in decoder.decode(logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.9), None):
        assert len(result) > 0
        assert result.confidences.min() >= 0.9
        assert np.all(np.diff(result.confidences) <= 0)
    for result in decoder.decode(logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0), None):
        assert len(result) == 100


def test_class_wise_and_agnostic_suppression() -> None:
    label_map: CheckpointLabelMap = contiguous_map()
    logits: torch.Tensor = torch.full((1, 3, 80), -10.0)
    logits[0, 0, 0] = 5.0  # person
    logits[0, 1, 0] = 4.0  # person, overlapping query 0
    logits[0, 2, 2] = 3.0  # car, overlapping query 0
    boxes: torch.Tensor = torch.tensor([[[0.5, 0.5, 0.4, 0.4], [0.52, 0.5, 0.4, 0.4], [0.5, 0.52, 0.4, 0.4]]])
    decoder: QueryDecoder = QueryDecoder(ClassScoring.SIGMOID, label_map)
    sizes: list[ImageSize] = [ImageSize(width=100, height=100)]
    class_wise: DetectionResult = decoder.decode(
        logits, boxes, sizes, PostProcessing(confidence_threshold=0.5, nms_iou_threshold=0.5), None
    )[0]
    assert class_wise.class_names == ("person", "car")
    agnostic: DetectionResult = decoder.decode(
        logits,
        boxes,
        sizes,
        PostProcessing(confidence_threshold=0.5, nms_iou_threshold=0.5, is_class_agnostic_nms=True),
        None,
    )[0]
    assert agnostic.class_names == ("person",)
    unsuppressed: DetectionResult = decoder.decode(
        logits, boxes, sizes, PostProcessing(confidence_threshold=0.5), None
    )[0]
    assert len(unsuppressed) == 3


def test_shapes_are_checked() -> None:
    decoder: QueryDecoder = QueryDecoder(ClassScoring.SOFTMAX_WITH_NO_OBJECT, category_id_map())
    assert decoder.logit_count == 92
    logits, boxes = random_outputs(91)
    with pytest.raises(ValueError, match="logits must have shape"):
        decoder.decode(logits, boxes, IMAGE_SIZES, PostProcessing(), None)
    logits, boxes = random_outputs(92)
    with pytest.raises(ValueError, match="image sizes"):
        decoder.decode(logits, boxes, IMAGE_SIZES[:1], PostProcessing(), None)
    with pytest.raises(ValueError, match="pred_boxes"):
        decoder.decode(logits, boxes[:, :5], IMAGE_SIZES, PostProcessing(), None)


def test_tensor_decoding_keeps_fixed_shapes_on_the_device() -> None:
    logits, boxes = random_outputs(80)
    decoder: QueryDecoder = QueryDecoder(ClassScoring.SIGMOID, contiguous_map())
    tensors: DetectionTensors = decoder.decode_tensors(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.9, max_detections=20), None
    )
    assert tensors.shape == (2, 20, 4)
    assert tensors.box_format is Box2DFormat.XYXY
    assert tensors.device == logits.device
    assert bool((tensors.confidences[:, 1:] <= tensors.confidences[:, :-1]).all())
    assert torch.equal(tensors.is_valid, tensors.confidences >= 0.9)
    results: list[DetectionResult] = decoder.decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.9, max_detections=20), None
    )
    for result, image_rows in zip(results, tensors.to_results(), strict=True):
        np.testing.assert_array_equal(result.xyxy, image_rows.xyxy)


def test_batched_suppression_equals_suppression_image_by_image() -> None:
    logits, boxes = random_outputs(80, seed=3)
    decoder: QueryDecoder = QueryDecoder(ClassScoring.SIGMOID, contiguous_map())
    for is_class_agnostic in (False, True):
        post_processing: PostProcessing = PostProcessing(
            confidence_threshold=0.3, max_detections=60, nms_iou_threshold=0.05, is_class_agnostic_nms=is_class_agnostic
        )
        results: list[DetectionResult] = decoder.decode(logits, boxes, IMAGE_SIZES, post_processing, None)
        unsuppressed: list[DetectionResult] = decoder.decode(
            logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.3, max_detections=60), None
        )
        for result, candidates, size in zip(results, unsuppressed, IMAGE_SIZES, strict=True):
            # The candidates of this checkpoint lie inside the image, so clipping leaves their boxes unchanged.
            assert candidates.xyxy[:, 2].max() < size.width and candidates.xyxy[:, 3].max() < size.height
            groups: torch.Tensor = (
                torch.zeros(len(candidates), dtype=torch.int64)
                if is_class_agnostic
                else torch.from_numpy(candidates.class_indices)
            )
            kept: torch.Tensor = batched_nms(
                torch.from_numpy(candidates.xyxy), torch.from_numpy(candidates.confidences), groups, 0.05
            )
            expected: DetectionResult = candidates.select(np.sort(kept.numpy()))
            assert 0 < len(result) < len(candidates)
            np.testing.assert_array_equal(result.xyxy, expected.xyxy)
            np.testing.assert_array_equal(result.class_indices, expected.class_indices)


def test_suppression_never_crosses_images() -> None:
    logits: torch.Tensor = torch.full((2, 1, 80), -10.0)
    logits[:, 0, 0] = torch.tensor([5.0, 4.0])
    boxes: torch.Tensor = torch.tensor([[[0.5, 0.5, 0.4, 0.4]], [[0.5, 0.5, 0.4, 0.4]]])
    decoder: QueryDecoder = QueryDecoder(ClassScoring.SIGMOID, contiguous_map())
    sizes: list[ImageSize] = [ImageSize(width=100, height=100)] * 2
    for is_class_agnostic in (False, True):
        post_processing: PostProcessing = PostProcessing(
            confidence_threshold=0.5, nms_iou_threshold=0.5, is_class_agnostic_nms=is_class_agnostic
        )
        assert [len(result) for result in decoder.decode(logits, boxes, sizes, post_processing, None)] == [1, 1]
