import itertools

import numpy as np
import pytest
import torch
from geometry import Box2dConverter, Box2DFormat

from object_detection.tensor_result import BoxTensorConversion

XYWH: np.ndarray[tuple[int, int], np.dtype[np.float64]] = np.array(
    [[10.0, 20.0, 30.0, 40.0], [0.5, 1.5, 2.0, 8.0], [100.0, 50.0, 7.0, 3.0]]
)


@pytest.mark.parametrize(
    ("source", "target"), list(itertools.product(list(Box2DFormat), repeat=2)), ids=lambda value: value.value
)
def test_conversion_matches_geometry(source: Box2DFormat, target: Box2DFormat) -> None:
    boxes: np.ndarray[tuple[int, int], np.dtype[np.float64]] = np.asarray(
        Box2dConverter.convert_format(XYWH, Box2DFormat.XYWH, source), dtype=np.float64
    )
    expected = Box2dConverter.convert_format(boxes, source, target)
    converted: torch.Tensor = BoxTensorConversion.convert(torch.from_numpy(boxes), source, target)
    np.testing.assert_allclose(converted.numpy(), expected, rtol=1e-12)


def test_equal_formats_are_not_copied_and_batches_keep_their_shape() -> None:
    boxes: torch.Tensor = torch.rand(2, 5, 4)
    assert BoxTensorConversion.convert(boxes, Box2DFormat.XYXY, Box2DFormat.TLBR) is boxes
    assert BoxTensorConversion.convert(boxes, Box2DFormat.XYXY, Box2DFormat.CXCYWH).shape == (2, 5, 4)


def test_invalid_boxes_are_rejected() -> None:
    with pytest.raises(ValueError, match="shape"):
        BoxTensorConversion.convert(torch.zeros(3, 5), Box2DFormat.XYXY, Box2DFormat.XYWH)
    with pytest.raises(ValueError, match="floating-point"):
        BoxTensorConversion.convert(torch.zeros(3, 4, dtype=torch.int64), Box2DFormat.XYXY, Box2DFormat.XYWH)
