import numpy as np
import pytest
import torch
from array_type import Float64Array, Int64Array
from array_utility import RowGroups
from geometry import Box2DFormat, Boxes2D
from image_tools import ImageSize
from object_detection_format import Coco80Class, Objects365Class
from torchvision.ops import batched_nms

from object_detection import DetectionBatch, DetectionResult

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
            DetectionResult(
                boxes=Boxes2D(np.concatenate([corners, corners + extents], axis=1), Box2DFormat.XYXY),
                confidences=generator.uniform(0.0, 1.0, count),
                class_indices=generator.integers(0, 3, count).astype(np.int64),
                class_set=Coco80Class,
                image_size=size,
            )
        )
    return results


def assert_same(result: DetectionResult, expected: DetectionResult) -> None:
    assert result.image_size == expected.image_size
    assert result.boxes.box_format is expected.boxes.box_format
    np.testing.assert_array_equal(result.boxes.value, expected.boxes.value)
    np.testing.assert_array_equal(result.confidences, expected.confidences)
    np.testing.assert_array_equal(result.class_indices, expected.class_indices)


class TestDetectionBatch:
    def test_images_are_views_of_the_packed_rows(self) -> None:
        results: list[DetectionResult] = make_results()
        batch: DetectionBatch = DetectionBatch.from_results(results)
        assert len(batch) == 3
        assert batch.row_groups.offsets.tolist() == [0, 12, 12, 19]
        assert batch.image_indices.tolist() == [0] * 12 + [2] * 7
        for result, expected in zip(batch, results, strict=True):
            assert_same(result, expected)
        assert_same(batch[-1], results[2])
        assert np.shares_memory(batch[2].confidences, batch.confidences)
        assert np.shares_memory(batch[2].boxes.value, batch.boxes.value)
        assert [len(result) for result in batch] == [12, 0, 7]
        for index in (3, -4):
            with pytest.raises(IndexError):
                _ = batch[index]

    def test_slices_and_selected_images_keep_their_rows(self) -> None:
        results: list[DetectionResult] = make_results()
        batch: DetectionBatch = DetectionBatch.from_results(results)
        tail: DetectionBatch = batch[1:]
        assert tail.image_sizes == SIZES[1:]
        assert_same(tail[1], results[2])
        rows, reordered = batch.select_images([2, 0, 2])
        assert reordered.row_groups.offsets.tolist() == [0, 7, 19, 26]
        np.testing.assert_array_equal(reordered.confidences, batch.confidences[rows])
        for result, position in zip(reordered, (2, 0, 2), strict=True):
            assert_same(result, results[position])
        with pytest.raises(IndexError):
            batch.select_images([3])

    def test_filters_and_sorting_match_each_image(self) -> None:
        results: list[DetectionResult] = make_results()
        batch: DetectionBatch = DetectionBatch.from_results(results)
        operations: list[tuple[Int64Array, list[Int64Array]]] = [
            (batch.rows_with_confidence(0.5), [np.flatnonzero(result.confidences >= 0.5) for result in results]),
            (batch.rows_of_classes(["bicycle"]), [np.flatnonzero(result.class_indices == 1) for result in results]),
            (batch.rows_by_confidence(), [np.argsort(-result.confidences) for result in results]),
        ]
        for rows, expected_rows in operations:
            for result, reference, reference_rows in zip(batch.select(rows), results, expected_rows, strict=True):
                assert_same(result, reference.select(reference_rows))

    def test_only_rows_ordered_by_image_are_selected(self) -> None:
        batch: DetectionBatch = DetectionBatch.from_results(make_results())
        rows: Int64Array = np.array([15, 3, 12, 0], dtype=np.int64)
        with pytest.raises(ValueError, match="non-decreasing"):
            batch.select(rows)
        with pytest.raises(IndexError, match="-1"):
            batch.select(np.array([3, -1], dtype=np.int64))
        with pytest.raises(IndexError, match="-1"):
            batch[0].select(np.array([-1], dtype=np.int64))
        ordered, _ = batch.row_groups.select(rows)
        selected: DetectionBatch = batch.select(ordered)
        assert selected.row_groups.counts.tolist() == [2, 0, 2]
        np.testing.assert_array_equal(selected.confidences, batch.confidences[[3, 0, 15, 12]])

    @pytest.mark.parametrize("is_class_agnostic", [False, True])
    def test_one_suppression_call_matches_each_image(self, *, is_class_agnostic: bool) -> None:
        results: list[DetectionResult] = make_results(seed=3)
        batch: DetectionBatch = DetectionBatch.from_results(results)
        suppressed: DetectionBatch = batch.select(
            batch.rows_after_suppression(0.3, is_class_agnostic=is_class_agnostic)
        )
        assert len(suppressed.confidences) < len(batch.confidences)
        for result, reference in zip(suppressed, results, strict=True):
            groups: torch.Tensor = torch.from_numpy(
                np.zeros(len(reference), dtype=np.int64) if is_class_agnostic else reference.class_indices
            )
            kept: torch.Tensor = batched_nms(
                torch.from_numpy(reference.xyxy), torch.from_numpy(reference.confidences), groups, 0.3
            )
            assert_same(result, reference.select(np.sort(kept.numpy())))
        with pytest.raises(ValueError, match="iou_threshold"):
            batch.rows_after_suppression(1.5)

    def test_roi_boxes_and_formats_cover_the_whole_batch(self) -> None:
        batch: DetectionBatch = DetectionBatch.from_results(make_results())
        roi_boxes: Float64Array = batch.roi_boxes()
        assert roi_boxes.shape == (19, 5)
        np.testing.assert_array_equal(roi_boxes[:, 0], batch.image_indices)
        xywh: DetectionBatch = batch.with_box_format(Box2DFormat.XYWH)
        assert xywh.boxes.box_format is Box2DFormat.XYWH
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
        assert joined.boxes.box_format is Box2DFormat.XYXY
        for result, expected in zip(joined, results, strict=True):
            np.testing.assert_allclose(result.xyxy, expected.xyxy)
        assert DetectionBatch.concatenate([first]) is first
        with pytest.raises(ValueError, match="at least one"):
            DetectionBatch.concatenate([])
        with pytest.raises(ValueError, match="at least one"):
            DetectionBatch.from_results([])

    def test_detections_of_different_class_sets_do_not_join(self) -> None:
        batches: list[DetectionBatch] = [
            DetectionBatch.empty(class_set, SIZES) for class_set in (Coco80Class, Objects365Class)
        ]
        with pytest.raises(ValueError, match="one class set"):
            DetectionBatch.concatenate(batches)
        with pytest.raises(ValueError, match="one class set"):
            DetectionBatch.from_results([batch[0] for batch in batches])

    def test_batch_without_detections(self) -> None:
        empty: DetectionBatch = DetectionBatch.empty(Coco80Class, SIZES)
        assert len(empty) == 3
        assert [len(result) for result in empty] == [0, 0, 0]
        assert empty.rows_after_suppression(0.5).tolist() == []
        assert empty.select(empty.rows_by_confidence()).row_groups.offsets.tolist() == [0, 0, 0, 0]
        assert empty.roi_boxes().shape == (0, 5)

    def test_row_groups_and_shapes_are_validated(self) -> None:
        boxes: Boxes2D[Float64Array] = Boxes2D(np.tile([0.0, 0.0, 1.0, 1.0], (2, 1)), Box2DFormat.XYXY)
        confidences: Float64Array = np.ones(2)
        classes: Int64Array = np.zeros(2, dtype=np.int64)
        two_rows: RowGroups = RowGroups(np.array([0, 2], dtype=np.int64))
        with pytest.raises(ValueError, match="row_groups must divide 2 detections among 1 images. got 3 among 1"):
            DetectionBatch(boxes, confidences, classes, Coco80Class, RowGroups(np.array([0, 3])), SIZES[:1])
        with pytest.raises(ValueError, match="row_groups must divide 2 detections among 2 images. got 2 among 1"):
            DetectionBatch(boxes, confidences, classes, Coco80Class, two_rows, SIZES[:2])
        with pytest.raises(ValueError, match="class_indices"):
            DetectionBatch(boxes, confidences, classes + 80, Coco80Class, two_rows, SIZES[:1])

    @pytest.mark.parametrize("value", [np.nan, np.inf, 1e30])
    def test_an_unusable_box_does_not_stop_the_suppression_of_others(self, value: float) -> None:
        batch: DetectionBatch = DetectionBatch(
            boxes=Boxes2D(
                np.array(
                    [[0.0, 0.0, 5.0, value], [20.0, 20.0, 30.0, 30.0], [0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 10.0, 10.0]]
                ),
                Box2DFormat.XYXY,
            ),
            confidences=np.array([0.6, 0.7, 0.9, 0.8]),
            class_indices=np.zeros(4, dtype=np.int64),
            class_set=Coco80Class,
            image_sizes=SIZES[:2],
            row_groups=RowGroups.from_counts(np.array([2, 2])),
        )
        assert batch.rows_after_suppression(0.5).tolist() == [0, 1, 2]
