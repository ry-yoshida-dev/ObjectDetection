import math
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from array_type import Float64Array
from conftest import load_id2label
from geometry import Box2DFormat
from image_tools import ImageSize
from object_detection_format import Coco80Class
from transformers import DetrImageProcessor, RTDetrImageProcessor

from object_detection import DatasetClassSet, DetectionBatch, PostProcessing
from object_detection.backends.detr.label_columns import DetrLabelColumns
from object_detection.backends.detr.query_decoder import DetrQueryDecoder
from object_detection.results.tensors import PaddedDetectionTensors

IMAGE_SIZES: list[ImageSize] = [ImageSize(width=640, height=480), ImageSize(width=300, height=500)]
QUERY_COUNT: int = 30


def contiguous_columns() -> DetrLabelColumns:
    return DetrLabelColumns.for_dataset(load_id2label("contiguous_coco_darknet_names"), DatasetClassSet.COCO80)


def category_id_columns() -> DetrLabelColumns:
    return DetrLabelColumns.for_dataset(load_id2label("category_id_coco_placeholders"), DatasetClassSet.COCO80)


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
    decoder: DetrQueryDecoder = DetrQueryDecoder(contiguous_columns(), is_softmax_scored=False)
    results: DetectionBatch = decoder.decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0, max_detections=QUERY_COUNT), None
    ).to_batch()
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
    decoder: DetrQueryDecoder = DetrQueryDecoder(label_columns, is_softmax_scored=True)
    results: DetectionBatch = decoder.decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0, max_detections=QUERY_COUNT), None
    ).to_batch()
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
    decoder: DetrQueryDecoder = DetrQueryDecoder(label_columns, is_softmax_scored=False)
    for result in decoder.decode(logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0), None).to_batch():
        assert len(result) == 100
        assert result.category_ids.min() >= 1
        assert 12 not in result.category_ids.tolist()


def test_class_filter_ranks_only_the_requested_classes() -> None:
    logits, boxes = random_outputs(80)
    decoder: DetrQueryDecoder = DetrQueryDecoder(contiguous_columns(), is_softmax_scored=False)
    post_processing: PostProcessing = PostProcessing(confidence_threshold=0.0, max_detections=5)
    every_class: DetectionBatch = decoder.decode(logits, boxes, IMAGE_SIZES, post_processing, None).to_batch()
    people: DetectionBatch = decoder.decode(
        logits, boxes, IMAGE_SIZES, post_processing, Coco80Class.indices_of(["person"])
    ).to_batch()
    for result, unfiltered in zip(people, every_class, strict=True):
        assert result.class_names == ("person",) * 5
        expected: np.ndarray[tuple[int], np.dtype[np.float32]] = np.sort(
            torch.sigmoid(logits[IMAGE_SIZES.index(result.image_size), :, 0]).numpy()
        )[::-1][:5]
        np.testing.assert_allclose(result.confidences, expected, rtol=1e-6)
        assert result.confidences.max() <= unfiltered.confidences.max()


def test_threshold_and_maximum_number_of_detections() -> None:
    logits, boxes = random_outputs(80)
    decoder: DetrQueryDecoder = DetrQueryDecoder(contiguous_columns(), is_softmax_scored=False)
    for result in decoder.decode(logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.9), None).to_batch():
        assert len(result) > 0
        assert result.confidences.min() >= 0.9
        assert np.all(np.diff(result.confidences) <= 0)
    for result in decoder.decode(logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0), None).to_batch():
        assert len(result) == 100


def test_queries_without_a_score_hide_no_detection() -> None:
    logits, boxes = random_outputs(80)
    logits[0, 0, 7] = 20.0
    expected: DetectionBatch = (
        DetrQueryDecoder(contiguous_columns(), is_softmax_scored=False)
        .decode(logits[:1, :1], boxes[:1, :1], IMAGE_SIZES[:1], PostProcessing(max_detections=1), None)
        .to_batch()
    )
    logits[0, 1:] = math.nan
    decoded: DetectionBatch = (
        DetrQueryDecoder(contiguous_columns(), is_softmax_scored=False)
        .decode(logits[:1], boxes[:1], IMAGE_SIZES[:1], PostProcessing(max_detections=1), None)
        .to_batch()
    )
    assert expected.class_indices.tolist() == decoded.class_indices.tolist() == [7]
    np.testing.assert_array_equal(decoded.xyxy, expected.xyxy)


def test_threads_do_not_get_the_image_sizes_of_each_other() -> None:
    decoder: DetrQueryDecoder = DetrQueryDecoder(contiguous_columns(), is_softmax_scored=False)

    def widths(width: int) -> set[float]:
        size: ImageSize = ImageSize(width=width, height=width)
        logits: torch.Tensor = torch.zeros(1, 1, 80)
        whole: torch.Tensor = torch.tensor([[[0.5, 0.5, 1.0, 1.0]]])
        return {
            float(decoder.decode(logits, whole, [size], PostProcessing(max_detections=1), None).boxes.value[0, 0, 2])
            for _ in range(1000)
        }

    interval: float = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(4) as threads:
            assert list(threads.map(widths, (100, 200, 300, 400))) == [{100.0}, {200.0}, {300.0}, {400.0}]
    finally:
        sys.setswitchinterval(interval)


def test_shapes_are_checked() -> None:
    decoder: DetrQueryDecoder = DetrQueryDecoder(category_id_columns(), is_softmax_scored=True)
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
    decoder: DetrQueryDecoder = DetrQueryDecoder(contiguous_columns(), is_softmax_scored=False)
    tensors: PaddedDetectionTensors = decoder.decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.9, max_detections=20), None
    )
    assert tensors.boxes.value.shape == (2, 20, 4)
    assert tensors.boxes.box_format is Box2DFormat.XYXY
    assert tensors.device == logits.device
    assert bool((tensors.confidences[:, 1:] <= tensors.confidences[:, :-1]).all())
    assert torch.equal(tensors.is_valid, tensors.confidences >= 0.9)


@pytest.mark.parametrize(
    ("is_softmax_scored", "label_columns", "logit_count"),
    [(False, contiguous_columns(), 80), (True, category_id_columns(), 92)],
)
def test_empty_boxes_are_ranked_but_are_no_detections(
    is_softmax_scored: bool, label_columns: DetrLabelColumns, logit_count: int
) -> None:
    logits, boxes = random_outputs(logit_count)
    # Every query but one has no size or is outside the image.
    boxes[:, 1::2, 2:] = 0.0
    boxes[:, 2::2, :2] = 5.0
    detections: PaddedDetectionTensors = DetrQueryDecoder(label_columns, is_softmax_scored=is_softmax_scored).decode(
        logits, boxes, IMAGE_SIZES, PostProcessing(confidence_threshold=0.0, max_detections=QUERY_COUNT * 80), None
    )
    batch: DetectionBatch = detections.to_batch()
    assert 0 < len(batch.confidences) < detections.is_valid.numel()
    for result, box in zip(batch, boxes[:, 0], strict=True):
        center: Float64Array = box[:2].double().numpy()
        half: Float64Array = box[2:].double().numpy() / 2
        size: Float64Array = np.array([result.image_size.width, result.image_size.height], dtype=np.float64)
        expected: Float64Array = np.concatenate([(center - half) * size, (center + half) * size])
        np.testing.assert_allclose(result.xyxy, np.tile(expected, (len(result), 1)), rtol=1e-4, atol=1e-2)
