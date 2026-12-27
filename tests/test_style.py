import numpy as np
import pytest
from array_type import Float64Array
from color import CategoricalPalette, PalettePreset
from image_size import ImageSize

from object_detection.visualization import (
    DetectionStyle,
    DrawOrder,
    LabelFormat,
    ReferenceLength,
    ScaledLength,
)

WIDTHS: Float64Array = np.array([30.0, 80.0])
HEIGHTS: Float64Array = np.array([40.0, 60.0])


def test_reference_lengths() -> None:
    size: ImageSize = ImageSize(width=400, height=300)
    np.testing.assert_allclose(ReferenceLength.IMAGE_DIAGONAL.lengths(size, WIDTHS, HEIGHTS), [500.0, 500.0])
    np.testing.assert_allclose(ReferenceLength.IMAGE_SHORT_SIDE.lengths(size, WIDTHS, HEIGHTS), [300.0, 300.0])
    np.testing.assert_allclose(ReferenceLength.IMAGE_LONG_SIDE.lengths(size, WIDTHS, HEIGHTS), [400.0, 400.0])
    np.testing.assert_allclose(ReferenceLength.BOX_DIAGONAL.lengths(size, WIDTHS, HEIGHTS), [50.0, 100.0])
    np.testing.assert_allclose(ReferenceLength.BOX_SHORT_SIDE.lengths(size, WIDTHS, HEIGHTS), [30.0, 60.0])


def test_scaled_length_scales_with_resolution_and_clamps() -> None:
    length: ScaledLength = ScaledLength(ratio=0.01, minimum=3, maximum=12)
    small: ImageSize = ImageSize(width=400, height=300)
    large: ImageSize = ImageSize(width=800, height=600)
    assert ScaledLength(ratio=0.01).pixels(small, WIDTHS, HEIGHTS).tolist() == [5, 5]
    assert ScaledLength(ratio=0.01).pixels(large, WIDTHS * 2, HEIGHTS * 2).tolist() == [10, 10]
    assert length.pixels(ImageSize(width=40, height=30), WIDTHS, HEIGHTS).tolist() == [3, 3]
    assert length.pixels(ImageSize(width=4000, height=3000), WIDTHS, HEIGHTS).tolist() == [12, 12]
    per_box: ScaledLength = ScaledLength(ratio=0.1, reference=ReferenceLength.BOX_SHORT_SIDE)
    assert per_box.pixels(small, WIDTHS, HEIGHTS).tolist() == [3, 6]
    with pytest.raises(ValueError, match="maximum"):
        ScaledLength(ratio=0.01, minimum=5, maximum=4)
    with pytest.raises(ValueError, match="negative"):
        ScaledLength(ratio=-0.01)


def test_label_format() -> None:
    confidences: Float64Array = np.array([0.923, 0.5])
    names: tuple[str, ...] = ("person", "自動車")
    assert LabelFormat().texts(names, confidences) == ["person 92%", "自動車 50%"]
    assert LabelFormat(confidence_decimals=1).texts(names, confidences) == [
        "person 92.3%",
        "自動車 50.0%",
    ]
    hidden: LabelFormat = LabelFormat(is_class_name_shown=False, is_confidence_shown=False)
    assert hidden.texts(names, confidences) == ["", ""]
    with pytest.raises(ValueError, match="confidence_decimals"):
        LabelFormat(confidence_decimals=-1)
    with pytest.raises(ValueError, match="line breaks"):
        LabelFormat(separator="\n")


def test_draw_orders() -> None:
    areas: Float64Array = np.array([10.0, 30.0, 20.0])
    confidences: Float64Array = np.array([0.9, 0.2, 0.5])
    assert DrawOrder.LARGEST_FIRST.order(areas, confidences).tolist() == [1, 2, 0]
    assert DrawOrder.LEAST_CONFIDENT_FIRST.order(areas, confidences).tolist() == [1, 2, 0]
    assert DrawOrder.INPUT.order(areas, confidences).tolist() == [0, 1, 2]


def test_default_palette_is_vivid() -> None:
    np.testing.assert_array_equal(DetectionStyle().palette.rgb, CategoricalPalette.from_preset(PalettePreset.VIVID).rgb)


def test_style_validation() -> None:
    with pytest.raises(ValueError, match="opacity"):
        DetectionStyle(fill_opacity=1.5)
    with pytest.raises(FileNotFoundError):
        DetectionStyle(font_path="/nonexistent/font.ttf")
