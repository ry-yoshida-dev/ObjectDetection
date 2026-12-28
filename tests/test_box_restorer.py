import numpy as np
import pytest
import torch
from geometry import Box2DFormat, Boxes2D
from image_tools import ContentPosition, ImageResizer, ImageSize, PaddedResizer

from object_detection.postprocessing import BoxRestorer

# 7x4 is enlarged 1.5 times to 10.5x6, rounded to 11x6; 24x12 is halved without a border.
IMAGE_SIZES: list[ImageSize] = [ImageSize(width=7, height=4), ImageSize(width=24, height=12)]


@pytest.mark.parametrize(
    ("position", "is_rounding_compensated", "left", "scale_x"),
    [
        (ContentPosition.TOP_LEFT, False, 0, 1.5),
        (ContentPosition.TOP_LEFT, True, 0, 11 / 7),
        (ContentPosition.CENTER, True, 1, 11 / 7),
    ],
)
def test_boxes_are_mapped_back_to_the_images(
    position: ContentPosition, is_rounding_compensated: bool, left: int, scale_x: float
) -> None:
    resizer: ImageResizer = PaddedResizer(
        size=ImageSize(width=14, height=6), position=position, is_rounding_compensated=is_rounding_compensated
    )
    boxes: Boxes2D[torch.Tensor] = Boxes2D(torch.tensor([[[4.0, 3.0, 2.0, 2.0]]] * 2), Box2DFormat.CXCYWH)
    restored: Boxes2D[torch.Tensor] = BoxRestorer(resizer=resizer).restore(boxes, IMAGE_SIZES)
    assert restored.box_format is Box2DFormat.XYXY
    offset: int = resizer.placement(IMAGE_SIZES[0]).left
    assert offset == left
    np.testing.assert_allclose(
        restored.value[0, 0].numpy(), [(3 - left) / scale_x, 2 / 1.5, (5 - left) / scale_x, 4 / 1.5], rtol=1e-6
    )
    border: int = resizer.placement(IMAGE_SIZES[1]).left
    np.testing.assert_allclose(restored.value[1, 0].numpy(), [6.0 - 2 * border, 4.0, 10.0 - 2 * border, 8.0])
