from pathlib import Path

import numpy as np
import pytest
from array_type import BoolArray, Float64Array, UInt8Array
from color import CategoricalPalette, PalettePreset
from geometry import Box2DFormat, Boxes2D
from image_drawing import ChannelOrder, Drawer, DrawingBackend, ScaledLength
from image_tools import ImageSize
from object_detection_format import Coco80Class
from PIL import Image

from object_detection import ClassSet, CustomClass, CustomClasses, DetectionBatch, DetectionResult
from object_detection.visualization import (
    ColorMode,
    DetectionStyle,
    DetectionVisualizer,
    LabelFormat,
)

VIVID: CategoricalPalette = CategoricalPalette.from_preset(PalettePreset.VIVID)
GRAY: tuple[int, int, int] = (128, 128, 128)
CJK_FONT: Path = Path("/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc")
# Ratios giving whole pixels on 400x300 (diagonal 500) and 1200x900 (diagonal 1500), so no rounding blurs the scaling.
EXACT_STYLE: DetectionStyle = DetectionStyle(
    line_width=ScaledLength(ratio=0.004),
    font_size=ScaledLength(ratio=0.03),
    horizontal_padding=ScaledLength(ratio=0.008),
    vertical_padding=ScaledLength(ratio=0.004),
)


def make_result(scale: float = 1.0) -> DetectionResult:
    xyxy: Float64Array = np.array(
        [[20, 0, 200, 280], [60, 100, 150, 200], [220, 60, 380, 180], [240, 200, 300, 260]], dtype=np.float64
    )
    return DetectionResult(
        boxes=Boxes2D(xyxy * scale, Box2DFormat.XYXY),
        confidences=np.array([0.95, 0.6, 0.8, 0.3]),
        class_indices=np.array([0, 2, 0, 16], dtype=np.int64),
        class_set=Coco80Class,
        image_size=ImageSize(width=round(400 * scale), height=round(300 * scale)),
    )


def gray_image(scale: float = 1.0) -> Image.Image:
    return Image.new("RGB", (round(400 * scale), round(300 * scale)), GRAY)


def pixel(image: Image.Image, x: int, y: int) -> tuple[int, int, int]:
    value: object = image.getpixel((x, y))
    assert isinstance(value, tuple)
    red, green, blue = (int(channel) for channel in value)
    return (red, green, blue)


def test_draws_pil_images_without_touching_the_input() -> None:
    image: Image.Image = gray_image()
    drawn: Image.Image = DetectionVisualizer().draw(image, make_result())
    assert isinstance(drawn, Image.Image)
    assert drawn.size == image.size
    assert pixel(image, 20, 150) == GRAY
    person: list[int] = VIVID.rgb[0].tolist()
    assert list(pixel(drawn, 20, 150)) == person
    assert list(pixel(drawn, 199, 150)) == person
    assert pixel(drawn, 100, 150) == GRAY


def test_draws_bgr_arrays_like_pil_images() -> None:
    style: DetectionStyle = DetectionStyle()
    expected: UInt8Array = np.asarray(DetectionVisualizer(style).draw(gray_image(), make_result()))
    bgr: UInt8Array = np.full((300, 400, 3), 128, dtype=np.uint8)
    drawn: UInt8Array = DetectionVisualizer(style).draw(bgr, make_result(), channel_order=ChannelOrder.BGR)
    np.testing.assert_array_equal(drawn[:, :, ::-1], expected)
    assert int(bgr.max()) == 128
    DetectionVisualizer(style).draw(bgr, make_result(), channel_order=ChannelOrder.BGR, is_in_place=True)
    np.testing.assert_array_equal(bgr[:, :, ::-1], expected)


def test_opencv_backend_draws_the_same_boxes_and_labels() -> None:
    pillow: UInt8Array = np.asarray(DetectionVisualizer().draw(gray_image(), make_result()))
    opencv_drawer: Drawer = DrawingBackend.OPENCV.create_drawer()
    opencv: UInt8Array = np.asarray(DetectionVisualizer(drawer=opencv_drawer).draw(gray_image(), make_result()))
    np.testing.assert_array_equal(pillow, opencv)


def test_label_sits_above_the_box_or_inside_when_clipped_at_the_top() -> None:
    style: DetectionStyle = DetectionStyle(label_format=LabelFormat(is_confidence_shown=False))
    drawn: Image.Image = DetectionVisualizer(style).draw(gray_image(), make_result())
    car: list[int] = VIVID.rgb[2].tolist()
    person: list[int] = VIVID.rgb[0].tolist()
    # The car box starts at row 100; its plate ends on that row and starts at its left edge.
    assert list(pixel(drawn, 62, 99)) == car
    assert pixel(drawn, 62, 110) == GRAY
    # The person box touches the top, so its plate is drawn inside it, from row 0 down.
    assert list(pixel(drawn, 21, 5)) == person
    assert list(pixel(drawn, 21, 10)) == person


def test_rendering_does_not_depend_on_resolution() -> None:
    small: Float64Array = np.asarray(DetectionVisualizer(EXACT_STYLE).draw(gray_image(), make_result()), np.float64)
    large_image: Image.Image = DetectionVisualizer(EXACT_STYLE).draw(gray_image(3.0), make_result(3.0))
    large: Float64Array = np.asarray(large_image.reduce(3), dtype=np.float64)
    fixed_style: DetectionStyle = DetectionStyle(
        line_width=ScaledLength(ratio=0.0, minimum=2),
        font_size=ScaledLength(ratio=0.0, minimum=15),
        horizontal_padding=ScaledLength(ratio=0.0, minimum=4),
        vertical_padding=ScaledLength(ratio=0.0, minimum=2),
    )
    fixed_image: Image.Image = DetectionVisualizer(fixed_style).draw(gray_image(3.0), make_result(3.0))
    fixed: Float64Array = np.asarray(fixed_image.reduce(3), dtype=np.float64)
    scaled_error: float = float(np.abs(large - small).mean())
    fixed_error: float = float(np.abs(fixed - small).mean())
    assert scaled_error < 1.0
    assert fixed_error > 4.0 * scaled_error
    # Outlines land on exactly the same pixels after scaling back.
    is_small_drawn: BoolArray = np.abs(small - 128).sum(axis=2) > 0
    is_large_drawn: BoolArray = np.abs(large - 128).sum(axis=2) > 0
    assert float((is_small_drawn != is_large_drawn).mean()) < 0.01


def test_empty_results_draw_nothing() -> None:
    image: Image.Image = gray_image()
    empty: DetectionResult = DetectionBatch.empty(Coco80Class, (ImageSize(width=400, height=300),))[0]
    assert np.asarray(DetectionVisualizer().draw(image, empty)).tolist() == np.asarray(image).tolist()


def test_small_boxes_are_drawn_over_large_ones() -> None:
    style: DetectionStyle = DetectionStyle(fill_opacity=1.0, label_format=LabelFormat(is_class_name_shown=False))
    drawn: Image.Image = DetectionVisualizer(style).draw(gray_image(), make_result())
    car: list[int] = VIVID.rgb[2].tolist()
    assert list(pixel(drawn, 100, 150)) == car


def test_color_modes() -> None:
    palette: CategoricalPalette = VIVID
    by_instance: Image.Image = DetectionVisualizer(DetectionStyle(color_mode=ColorMode.BY_INSTANCE)).draw(
        gray_image(), make_result()
    )
    assert list(pixel(by_instance, 20, 150)) == palette.rgb[0].tolist()
    assert list(pixel(by_instance, 379, 150)) == palette.rgb[2].tolist()
    single: Image.Image = DetectionVisualizer(DetectionStyle(color_mode=ColorMode.SINGLE)).draw(
        gray_image(), make_result()
    )
    assert pixel(single, 20, 150) == pixel(single, 379, 150) == (0, 194, 255)


def test_confidence_fades_outlines() -> None:
    style: DetectionStyle = DetectionStyle(is_opacity_by_confidence=True, minimum_opacity=0.0)
    drawn: Image.Image = DetectionVisualizer(style).draw(gray_image(), make_result())
    dog: Float64Array = VIVID.rgb[16].astype(np.float64)
    expected: Float64Array = 0.3 * dog + 0.7 * 128.0
    np.testing.assert_allclose(pixel(drawn, 240, 230), expected, atol=1.0)


def test_rejects_mismatched_inputs() -> None:
    visualizer: DetectionVisualizer = DetectionVisualizer()
    with pytest.raises(ValueError, match="image size"):
        visualizer.draw(Image.new("RGB", (100, 100)), make_result())
    with pytest.raises(ValueError, match="channel_order"):
        visualizer.draw(np.zeros((300, 400, 3), dtype=np.uint8), make_result())  # type: ignore[call-overload]


@pytest.mark.skipif(not CJK_FONT.is_file(), reason="needs the Hiragino font of macOS")
def test_cjk_class_names_render_with_a_cjk_font() -> None:
    japanese: ClassSet = CustomClasses((CustomClass(1, "人"), CustomClass(2, "自動車")))
    result: DetectionResult = DetectionResult(
        boxes=Boxes2D(np.array([[50, 100, 300, 250]], dtype=np.float64), Box2DFormat.XYXY),
        confidences=np.array([0.9]),
        class_indices=np.array([1], dtype=np.int64),
        class_set=japanese,
        image_size=ImageSize(width=400, height=300),
    )
    drawn: UInt8Array = np.asarray(
        DetectionVisualizer(DetectionStyle(font_path=str(CJK_FONT))).draw(gray_image(), result)
    )
    plate: UInt8Array = drawn[80:100, 50:150]
    assert len(np.unique(plate.reshape(-1, 3), axis=0)) > 10


def test_boxes_of_any_format_draw_alike() -> None:
    corners: DetectionResult = make_result()
    xywh: DetectionResult = corners.with_box_format(Box2DFormat.XYWH)
    assert xywh.boxes.box_format is Box2DFormat.XYWH
    expected: UInt8Array = np.asarray(DetectionVisualizer(EXACT_STYLE).draw(gray_image(), corners))
    drawn: UInt8Array = np.asarray(DetectionVisualizer(EXACT_STYLE).draw(gray_image(), xywh))
    np.testing.assert_array_equal(drawn, expected)


def test_a_box_over_the_edges_is_drawn_along_them() -> None:
    images: list[Image.Image] = []
    for corners in ([-30.0, -20.0, 450.0, 330.0], [0.0, 0.0, 400.0, 300.0]):
        result: DetectionResult = DetectionResult(
            boxes=Boxes2D(np.array([corners]), Box2DFormat.XYXY),
            confidences=np.array([0.9]),
            class_indices=np.zeros(1, dtype=np.int64),
            class_set=Coco80Class,
            image_size=ImageSize(width=400, height=300),
        )
        drawn: Image.Image = DetectionVisualizer(EXACT_STYLE).draw(gray_image(), result)
        assert isinstance(drawn, Image.Image)
        images.append(drawn)
    np.testing.assert_array_equal(np.asarray(images[0]), np.asarray(images[1]))
    for x, y in ((0, 150), (399, 150), (200, 299)):
        assert list(pixel(images[0], x, y)) == VIVID.rgb[0].tolist()
