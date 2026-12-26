from dataclasses import fields

import numpy as np
import pytest
from color import PalettePreset
from dataclass_initializer import DataclassInitializer
from image_drawing import BoxLabelPlacement, LabelOverlapAvoidance, LabelPosition, OpenCVDrawer, StrokeAlignment
from omegaconf import OmegaConf

from object_detection import (
    ColorMode,
    DetectionStyle,
    DetectionStyleConfig,
    ReferenceLength,
    ScaledLength,
    VisualizerConfig,
)


def test_default_section_builds_the_default_style() -> None:
    style: DetectionStyle = DataclassInitializer.build(DetectionStyleConfig, OmegaConf.create({})).to_style()
    default: DetectionStyle = DetectionStyle()
    colors: set[str] = {"palette", "single_color", "text_color"}
    for field in fields(DetectionStyle):
        if field.name not in colors:
            assert getattr(style, field.name) == getattr(default, field.name), field.name
    np.testing.assert_array_equal(style.palette.rgb, default.palette.rgb)
    assert style.single_color.to_rgb_int == default.single_color.to_rgb_int
    assert style.text_color.dark.to_rgb_int == default.text_color.dark.to_rgb_int
    assert style.text_color.light.to_rgb_int == default.text_color.light.to_rgb_int


def test_section_maps_onto_the_style() -> None:
    section: dict[str, object] = {
        "line_width": {"ratio": 0.012, "minimum": 2, "maximum": None, "reference": "box_short_side"},
        "stroke_alignment": "center",
        "color_mode": "single",
        "palette": {"hex_colors": ["#ff0000", "#00ff00"]},
        "label_placement": {"positions": ["inside_top_left"], "avoidance": "iterated"},
        "single_color": "#123456",
        "label_format": {"is_confidence_shown": False},
        "fill_opacity": 0.2,
    }
    style: DetectionStyle = DataclassInitializer.build(DetectionStyleConfig, OmegaConf.create(section)).to_style()
    assert style.line_width == ScaledLength(ratio=0.012, minimum=2, reference=ReferenceLength.BOX_SHORT_SIDE)
    assert style.stroke_alignment is StrokeAlignment.CENTER
    assert style.color_mode is ColorMode.SINGLE
    assert style.palette.rgb.tolist() == [[255, 0, 0], [0, 255, 0]]
    assert style.label_placement == BoxLabelPlacement(
        positions=(LabelPosition.INSIDE_TOP_LEFT,), avoidance=LabelOverlapAvoidance.ITERATED
    )
    assert style.single_color.to_rgb_int.value == (0x12, 0x34, 0x56)
    assert not style.label_format.is_confidence_shown
    assert style.fill_opacity == 0.2


@pytest.mark.parametrize(
    ("section", "error", "message"),
    [
        ({"palette": {"hex_colors": ["red"]}}, ValueError, "red"),
        ({"single_color": "red"}, ValueError, "red"),
        ({"label_placement": {"positions": ["somewhere"]}}, ValueError, "somewhere"),
        ({"fill_opacity": 2.0}, ValueError, "opacity"),
        ({"fill_opacity": 1}, TypeError, "fill_opacity"),
        ({"font_path": "missing-font.ttf"}, FileNotFoundError, "font"),
    ],
)
def test_invalid_sections_fail_when_built(section: dict[str, object], error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        DataclassInitializer.build(DetectionStyleConfig, OmegaConf.create(section))


def test_visualizer_section_chooses_the_drawing_backend() -> None:
    config: VisualizerConfig = DataclassInitializer.build(
        VisualizerConfig,
        OmegaConf.create({"drawer": {"backend": "opencv"}, "style": {"palette": {"preset": "okabe_ito"}}}),
    )
    assert config.style.palette.preset is PalettePreset.OKABE_ITO
    assert isinstance(config.build().drawer, OpenCVDrawer)
