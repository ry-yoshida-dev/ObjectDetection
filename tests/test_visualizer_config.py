from dataclasses import fields

import numpy as np
import pytest
from color import PalettePreset
from color.container import Hex
from dataclass_initializer import DataclassInitializer
from image_drawing import (
    BoxLabelPlacement,
    LabelOverlapAvoidance,
    LabelPositionRanks,
    OpenCVDrawer,
    StrokeAlignment,
)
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
    for field in fields(DetectionStyle):
        if field.name != "palette":
            assert getattr(style, field.name) == getattr(default, field.name), field.name
    np.testing.assert_array_equal(style.palette.rgb, default.palette.rgb)


def test_section_maps_onto_the_style() -> None:
    section: dict[str, object] = {
        "line_width": {"ratio": 0.012, "minimum": 2, "maximum": None, "reference": "box_short_side"},
        "stroke_alignment": "center",
        "color_mode": "single",
        "palette": {"colors": [{"value": "#ff0000"}, {"value": "#00ff00"}]},
        "label_placement": {
            "ranks": {"above_left": None, "inside_top_left": 1, "above_right": None},
            "avoidance": "iterated",
        },
        "single_color": {"value": "#123456"},
        "text_color": {"dark": {"value": "#000000"}, "minimum_light_contrast": 4.5},
        "label_format": {"is_confidence_shown": False},
        "fill_opacity": 0.2,
    }
    style: DetectionStyle = DataclassInitializer.build(DetectionStyleConfig, OmegaConf.create(section)).to_style()
    assert style.line_width == ScaledLength(ratio=0.012, minimum=2, reference=ReferenceLength.BOX_SHORT_SIDE)
    assert style.stroke_alignment is StrokeAlignment.CENTER
    assert style.color_mode is ColorMode.SINGLE
    assert style.palette.rgb.tolist() == [[255, 0, 0], [0, 255, 0]]
    assert style.label_placement == BoxLabelPlacement(
        ranks=LabelPositionRanks(above_left=None, inside_top_left=1, above_right=None),
        avoidance=LabelOverlapAvoidance.ITERATED,
    )
    assert style.single_color == Hex(value="#123456")
    assert style.text_color.dark == Hex(value="#000000")
    assert style.text_color.minimum_light_contrast == 4.5
    assert not style.label_format.is_confidence_shown
    assert style.fill_opacity == 0.2


@pytest.mark.parametrize(
    ("section", "error", "message"),
    [
        ({"palette": {"colors": [{"value": "red"}]}}, ValueError, "red"),
        ({"single_color": {"value": "red"}}, ValueError, "red"),
        ({"text_color": {"light": {"value": "white"}}}, ValueError, "white"),
        ({"label_placement": {"ranks": {"somewhere": 1}}}, ValueError, "somewhere"),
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
