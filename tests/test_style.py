import numpy as np
import pytest
from array_type import Float64Array
from color import CategoricalPalette, PalettePreset

from object_detection.visualization import (
    DetectionStyle,
    DrawOrder,
    LabelFormat,
)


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
