import numpy as np
import pytest
import torch
from array_type import Float64Array, Int64Array
from geometry import Box2DFormat, Boxes2D
from torchvision.ops import batched_nms

from object_detection import DatasetLabelSet, DetectionBatch, DetectionResult, ImageSize, LabelSet

COCO: LabelSet = DatasetLabelSet.COCO.label_set
SIZES: tuple[ImageSize, ...] = (
    ImageSize(width=200, height=100),
    ImageSize(width=50, height=50),
    ImageSize(width=120, height=90),
)


def make_results(seed: int = 0) -> list[DetectionResult]:
    generator: np.random.Generator = np.random.default_rng(seed)
    results: list[DetectionResult] = []
    for count, size in zip((12, 0, 7), SIZES, strict=True):
        corners: Float64Array = generator.uniform(0.0, 0.6, (count, 2)) * [size.width, size.height]
        extents: Float64Array = generator.uniform(0.1, 0.4, (count, 2)) * [size.width, size.height]
        results.append(
            DetectionResult.from_xyxy(
                xyxy=np.concatenate([corners, corners + extents], axis=1),
                confidences=generator.uniform(0.0, 1.0, count),
                class_indices=generator.integers(0, 3, count).astype(np.int64),
                label_set=COCO,
                image_size=size,
            )
        )
    return results


def assert_same(result: DetectionResult, expected: DetectionResult) -> None:
    assert result.image_size == expected.image_size
    assert result.box_format is expected.box_format
    np.testing.assert_array_equal(result.boxes.value, expected.boxes.value)
    np.testing.assert_array_equal(result.confidences, expected.confidences)
    np.testing.assert_array_equal(result.class_indices, expected.class_indices)


class TestDetectionBatch:
    def test_images_are_views_of_the_packed_rows(self) -> None:
        results: list[DetectionResult] = make_results()
        batch: DetectionBatch = DetectionBatch.from_results(results)
        assert len(batch) == 3
        assert batch.detection_count == 19
        assert batch.offsets.tolist() == [0, 12, 12, 19]
        assert batch.image_indices.tolist() == [0] * 12 + [2] * 7
        for result, expected in zip(batch, results, strict=True):
            assert_same(result, expected)
        assert_same(batch[-1], results[2])
        assert np.shares_memory(batch[2].confidences, batch.confidences)
        assert [len(result) for result in batch.to_results()] == [12, 0, 7]
        with pytest.raises(IndexError):
            _ = batch[3]

    def test_slices_and_selected_images_keep_their_rows(self) -> None:
        results: list[DetectionResult] = make_results()
        batch: DetectionBatch = DetectionBatch.from_results(results)
        tail: DetectionBatch = batch[1:]
        assert tail.image_sizes == SIZES[1:]
        assert_same(tail[1], results[2])
        reordered: DetectionBatch = batch.select_images([2, 0, 2])
        assert reordered.offsets.tolist() == [0, 7, 19, 26]
        for result, position in zip(reordered, (2, 0, 2), strict=True):
            assert_same(result, results[position])
        with pytest.raises(IndexError):
            batch.select_images([3])

    def test_filters_and_sorting_match_each_image(self) -> None:
        results: list[DetectionResult] = make_results()
        batch: DetectionBatch = DetectionBatch.from_results(results)
        operations: list[tuple[DetectionBatch, list[DetectionResult]]] = [
            (batch.filter_by_confidence(0.5), [result.filter_by_confidence(0.5) for result in results]),
            (
                batch.filter_by_class_names(["bicycle"]),
                [result.filter_by_class_names(["bicycle"]) for result in results],
            ),
            (batch.sort_by_confidence(), [result.sort_by_confidence() for result in results]),
        ]
        for operated, expected in operations:
            for result, reference in zip(operated, expected, strict=True):
                assert_same(result, reference)

    def test_rows_selected_in_any_order_are_grouped_by_image(self) -> None:
        batch: DetectionBatch = DetectionBatch.from_results(make_results())
        rows: Int64Array = np.array([15, 3, 12, 0], dtype=np.int64)
        selected: DetectionBatch = batch.select(rows)
        assert selected.counts.tolist() == [2, 0, 2]
        np.testing.assert_array_equal(selected.confidences, batch.confidences[[3, 0, 15, 12]])

    @pytest.mark.parametrize("is_class_agnostic", [False, True])
    def test_one_suppression_call_matches_each_image(self, *, is_class_agnostic: bool) -> None:
        results: list[DetectionResult] = make_results(seed=3)
        suppressed: DetectionBatch = DetectionBatch.from_results(results).suppress(
            0.3, is_class_agnostic=is_class_agnostic
        )
        for result, reference in zip(suppressed, results, strict=True):
            groups: torch.Tensor = torch.from_numpy(
                np.zeros(len(reference), dtype=np.int64) if is_class_agnostic else reference.class_indices
            )
            kept: torch.Tensor = batched_nms(
                torch.from_numpy(reference.xyxy), torch.from_numpy(reference.confidences), groups, 0.3
            )
            assert_same(result, reference.select(np.sort(kept.numpy())))
        with pytest.raises(ValueError, match="iou_threshold"):
            DetectionBatch.from_results(results).suppress(1.5)

    def test_roi_boxes_and_formats_cover_the_whole_batch(self) -> None:
        batch: DetectionBatch = DetectionBatch.from_results(make_results())
        roi_boxes: Float64Array = batch.roi_boxes()
        assert roi_boxes.shape == (19, 5)
        np.testing.assert_array_equal(roi_boxes[:, 0], batch.image_indices)
        xywh: DetectionBatch = batch.with_box_format(Box2DFormat.XYWH)
        assert xywh.box_format is Box2DFormat.XYWH
        np.testing.assert_allclose(xywh.xyxy, batch.xyxy)
        assert batch.with_box_format(Box2DFormat.TLBR) is batch
        np.testing.assert_allclose(xywh[2].xyxy, batch[2].xyxy)
        assert batch.category_ids.shape == (19,)
        assert len(batch.class_names) == 19

    def test_batches_join_in_order(self) -> None:
        results: list[DetectionResult] = make_results()
        first: DetectionBatch = DetectionBatch.from_results(results[:2])
        second: DetectionBatch = DetectionBatch.from_results(results[2:]).with_box_format(Box2DFormat.XYWH)
        joined: DetectionBatch = DetectionBatch.concatenate([first, second])
        assert joined.box_format is Box2DFormat.XYXY
        for result, expected in zip(joined, results, strict=True):
            np.testing.assert_allclose(result.xyxy, expected.xyxy)
        assert DetectionBatch.concatenate([first]) is first
        with pytest.raises(ValueError, match="at least one"):
            DetectionBatch.concatenate([])
        with pytest.raises(ValueError, match="at least one"):
            DetectionBatch.from_results([])

    def test_batch_without_detections(self) -> None:
        empty: DetectionBatch = DetectionBatch.empty(COCO, SIZES)
        assert len(empty) == 3
        assert empty.detection_count == 0
        assert [len(result) for result in empty] == [0, 0, 0]
        assert empty.suppress(0.5).detection_count == 0
        assert empty.sort_by_confidence().offsets.tolist() == [0, 0, 0, 0]
        assert empty.roi_boxes().shape == (0, 5)

    def test_offsets_and_shapes_are_validated(self) -> None:
        boxes: Boxes2D = Boxes2D.register(value=np.tile([0.0, 0.0, 1.0, 1.0], (2, 1)), box2d_format=Box2DFormat.XYXY)
        confidences: Float64Array = np.ones(2)
        classes: Int64Array = np.zeros(2, dtype=np.int64)
        with pytest.raises(ValueError, match="offsets must rise"):
            DetectionBatch(boxes, confidences, classes, np.array([0, 3], dtype=np.int64), SIZES[:1], COCO)
        with pytest.raises(ValueError, match="offsets must have shape"):
            DetectionBatch(boxes, confidences, classes, np.array([0, 2], dtype=np.int64), SIZES[:2], COCO)
        with pytest.raises(ValueError, match="counts"):
            DetectionBatch.from_counts(boxes, confidences, classes, np.array([3, -1], dtype=np.int64), SIZES[:2], COCO)
        with pytest.raises(ValueError, match="class_indices"):
            DetectionBatch(boxes, confidences, classes + 80, np.array([0, 2], dtype=np.int64), SIZES[:1], COCO)
