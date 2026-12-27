from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from array_type import Float64Array
from conftest import load_id2label
from geometry import Box2DFormat
from image_size import ImageSize
from object_detection_format import Coco80Class
from transformers import DetrImageProcessor, RTDetrImageProcessor

from object_detection import (
    DatasetLabelSet,
    DetectionBatch,
    PostProcessing,
)
from object_detection.backends.detr.checkpoint import DetrLabelColumns
from object_detection.backends.detr.class_scoring import DetrClassScoring
from object_detection.backends.detr.query_decoder import DetrQueryDecoder
from object_detection.result.tensors import DetectionTensors

IMAGE_SIZES: list[ImageSize] = [ImageSize(width=640, height=480), ImageSize(width=300, height=500)]
QUERY_COUNT: int = 30


def contiguous_columns() -> DetrLabelColumns:
    return DetrLabelColumns.for_dataset(load_id2label("contiguous_coco_darknet_names"), DatasetLabelSet.COCO80)


def category_id_columns() -> DetrLabelColumns:
    return DetrLabelColumns.for_dataset(load_id2label("category_id_coco_placeholders"), DatasetLabelSet.COCO80)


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
    decoder: DetrQueryDecoder = DetrQueryDecoder(DetrClassScoring.SIGMOID, contiguous_columns())
    results: DetectionBatch = decoder.decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0, max_detections=QUERY_COUNT), None
    )[0].to_batch()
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
    label_columns: DetrLabelColumns = category_id_columns()
    logits, boxes = random_outputs(92)
    placeholder_columns: torch.Tensor = torch.from_numpy(
        np.flatnonzero(label_columns.column_indices == DetrLabelColumns.PLACEHOLDER)
    )
    logits[..., placeholder_columns] = -100.0
    decoder: DetrQueryDecoder = DetrQueryDecoder(DetrClassScoring.SOFTMAX_WITH_NO_OBJECT, label_columns)
    results: DetectionBatch = decoder.decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0, max_detections=QUERY_COUNT), None
    )[0].to_batch()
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
    label_columns: DetrLabelColumns = category_id_columns()
    logits, boxes = random_outputs(91)
    logits[..., 0] = 50.0
    logits[..., 12] = 50.0
    decoder: DetrQueryDecoder = DetrQueryDecoder(DetrClassScoring.SIGMOID, label_columns)
    for result in decoder.decode(logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0), None)[
        0
    ].to_batch():
        assert len(result) == 100
        assert result.category_ids.min() >= 1
        assert 12 not in result.category_ids.tolist()


def test_class_filter_ranks_only_the_requested_classes() -> None:
    logits, boxes = random_outputs(80)
    decoder: DetrQueryDecoder = DetrQueryDecoder(DetrClassScoring.SIGMOID, contiguous_columns())
    post_processing: PostProcessing = PostProcessing(confidence_threshold=0.0, max_detections=5)
    every_class: DetectionBatch = decoder.decode(logits, boxes, IMAGE_SIZES, post_processing, None)[0].to_batch()
    people: DetectionBatch = decoder.decode(
        logits, boxes, IMAGE_SIZES, post_processing, Coco80Class.indices_of(["person"])
    )[0].to_batch()
    for result, unfiltered in zip(people, every_class, strict=True):
        assert result.class_names == ("person",) * 5
        expected: np.ndarray[tuple[int], np.dtype[np.float32]] = np.sort(
            torch.sigmoid(logits[IMAGE_SIZES.index(result.image_size), :, 0]).numpy()
        )[::-1][:5]
        np.testing.assert_allclose(result.confidences, expected, rtol=1e-6)
        assert result.confidences.max() <= unfiltered.confidences.max()


def test_threshold_and_maximum_number_of_detections() -> None:
    logits, boxes = random_outputs(80)
    decoder: DetrQueryDecoder = DetrQueryDecoder(DetrClassScoring.SIGMOID, contiguous_columns())
    for result in decoder.decode(logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.9), None)[
        0
    ].to_batch():
        assert len(result) > 0
        assert result.confidences.min() >= 0.9
        assert np.all(np.diff(result.confidences) <= 0)
    for result in decoder.decode(logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0), None)[
        0
    ].to_batch():
        assert len(result) == 100


def test_shapes_are_checked() -> None:
    decoder: DetrQueryDecoder = DetrQueryDecoder(DetrClassScoring.SOFTMAX_WITH_NO_OBJECT, category_id_columns())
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
    decoder: DetrQueryDecoder = DetrQueryDecoder(DetrClassScoring.SIGMOID, contiguous_columns())
    tensors: DetectionTensors = decoder.decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.9, max_detections=20), None
    )[0]
    assert tensors.boxes.value.shape == (2, 20, 4)
    assert tensors.box_format is Box2DFormat.XYXY
    assert tensors.device == logits.device
    assert bool((tensors.confidences[:, 1:] <= tensors.confidences[:, :-1]).all())
    assert torch.equal(tensors.is_valid, tensors.confidences >= 0.9)


@pytest.mark.parametrize(
    ("scoring", "label_columns", "logit_count"),
    [
        (DetrClassScoring.SIGMOID, contiguous_columns(), 80),
        (DetrClassScoring.SOFTMAX_WITH_NO_OBJECT, category_id_columns(), 92),
    ],
)
def test_other_outputs_of_a_query_follow_its_detections(
    scoring: DetrClassScoring, label_columns: DetrLabelColumns, logit_count: int
) -> None:
    logits, boxes = random_outputs(logit_count)
    # Queries of zero size and outside the image, whose rows are ranked but are no detections.
    boxes[:, 3, 2:] = 0.0
    boxes[:, 4, :2] = 5.0
    # A second head predicts a vector per query, which here holds the query's normalized box.
    detections, query_indices = DetrQueryDecoder(scoring, label_columns).decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.3, max_detections=QUERY_COUNT), None
    )
    candidates: torch.Tensor = boxes[torch.arange(len(IMAGE_SIZES))[:, None], query_indices]
    rows: torch.Tensor = detections.valid_rows()
    batch: DetectionBatch = detections.pack(rows).to_batch()
    vectors: Float64Array = candidates.flatten(0, 1)[rows].double().numpy()
    assert 0 < len(vectors) == len(batch.confidences) < query_indices.numel()
    kept_queries: torch.Tensor = query_indices.flatten()[rows]
    assert not bool(torch.isin(kept_queries, torch.tensor([3, 4])).any())
    sizes: np.ndarray[tuple[int, ...], np.dtype[np.int64]] = np.array(
        [[size.width, size.height] for size in IMAGE_SIZES]
    )[batch.image_indices]
    centers: Float64Array = vectors[:, :2] * sizes
    extents: Float64Array = vectors[:, 2:] * sizes
    expected: Float64Array = np.concatenate([centers - extents / 2, centers + extents / 2], axis=1)
    np.testing.assert_allclose(batch.xyxy, np.clip(expected, 0, np.tile(sizes, 2)), rtol=1e-4, atol=1e-2)
