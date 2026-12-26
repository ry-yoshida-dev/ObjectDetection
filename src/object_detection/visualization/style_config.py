from dataclasses import dataclass
from pathlib import Path

from color import PaletteConfig, ReadableTextColorConfig
from color.container import Hex
from image_drawing import StrokeAlignment
from image_drawing.configs import BoxLabelPlacementConfig

from .color_mode import ColorMode
from .draw_order import DrawOrder
from .label_format import LabelFormat
from .scaled_length import ScaledLength
from .style import DetectionStyle

_DEFAULT_STYLE: DetectionStyle = DetectionStyle()


@dataclass(frozen=True, kw_only=True)
class DetectionStyleConfig:
    """
    ``DetectionStyle`` in the shape of a configuration file section, built by any dataclass builder.

    The fields are those of ``DetectionStyle``, with the color as a hex string (``"#00c2ff"``), the font as a path
    string, and the palette, text colors and label placement as the configuration sections of ``color`` and
    ``image_drawing``, so a YAML section maps one-to-one onto them; the defaults are those of ``DetectionStyle()``.

    Attributes
    ----------
    line_width : ScaledLength
        Width of the box outlines.
    font_size : ScaledLength
        Font size of the labels.
    horizontal_padding : ScaledLength
        Space between the text and the left and right plate edges.
    vertical_padding : ScaledLength
        Space between the text and the top and bottom plate edges.
    stroke_alignment : StrokeAlignment
        Side of the box edges the outline is drawn on.
    color_mode : ColorMode
        What decides each detection's color.
    palette : color.PaletteConfig
        Palette of the ``BY_CLASS`` and ``BY_INSTANCE`` modes: a preset name or hex colors.
    single_color : str
        Hex color of every detection in the ``SINGLE`` mode.
    label_format : LabelFormat
        Parts of the label text.
    text_color : color.ReadableTextColorConfig
        Dark and light text colors, chosen per plate by contrast.
    label_placement : image_drawing.configs.BoxLabelPlacementConfig
        Positions around each outline the label may take, and how labels avoid each other.
    font_path : str | None
        TrueType or OpenType font of the labels, or None for Pillow's bundled font.
    font_index : int
        Face to load from a font collection.
    plate_opacity : float
        Weight of the label plates in ``[0, 1]``.
    fill_opacity : float
        Weight of the translucent box fill in ``[0, 1]``.
    is_opacity_by_confidence : bool
        Whether outlines and fills fade with lower confidence.
    minimum_opacity : float
        Outline opacity at confidence 0 when fading by confidence.
    draw_order : DrawOrder
        Order the detections are drawn in.
    confidence_threshold : float
        Detections less confident than this are not drawn.

    Raises
    ------
    ValueError
        If a color is not a ``#rrggbb`` string, a label position is unknown, or ``DetectionStyle`` refuses a value.
    FileNotFoundError
        If ``font_path`` does not exist.
    """

    line_width: ScaledLength = _DEFAULT_STYLE.line_width
    font_size: ScaledLength = _DEFAULT_STYLE.font_size
    horizontal_padding: ScaledLength = _DEFAULT_STYLE.horizontal_padding
    vertical_padding: ScaledLength = _DEFAULT_STYLE.vertical_padding
    stroke_alignment: StrokeAlignment = _DEFAULT_STYLE.stroke_alignment
    color_mode: ColorMode = _DEFAULT_STYLE.color_mode
    palette: PaletteConfig = PaletteConfig()
    single_color: str = "#00c2ff"
    label_format: LabelFormat = _DEFAULT_STYLE.label_format
    text_color: ReadableTextColorConfig = ReadableTextColorConfig()
    label_placement: BoxLabelPlacementConfig = BoxLabelPlacementConfig()
    font_path: str | None = None
    font_index: int = _DEFAULT_STYLE.font_index
    plate_opacity: float = _DEFAULT_STYLE.plate_opacity
    fill_opacity: float = _DEFAULT_STYLE.fill_opacity
    is_opacity_by_confidence: bool = _DEFAULT_STYLE.is_opacity_by_confidence
    minimum_opacity: float = _DEFAULT_STYLE.minimum_opacity
    draw_order: DrawOrder = _DEFAULT_STYLE.draw_order
    confidence_threshold: float = _DEFAULT_STYLE.confidence_threshold

    def __post_init__(self) -> None:
        _ = self.to_style()

    def to_style(self) -> DetectionStyle:
        """
        Build the style of this configuration.

        Returns
        -------
        DetectionStyle
            The style.
        """
        return DetectionStyle(
            line_width=self.line_width,
            font_size=self.font_size,
            horizontal_padding=self.horizontal_padding,
            vertical_padding=self.vertical_padding,
            stroke_alignment=self.stroke_alignment,
            color_mode=self.color_mode,
            palette=self.palette.build(),
            single_color=Hex(value=self.single_color),
            label_format=self.label_format,
            text_color=self.text_color.build(),
            label_placement=self.label_placement.build(),
            font_path=None if self.font_path is None else Path(self.font_path),
            font_index=self.font_index,
            plate_opacity=self.plate_opacity,
            fill_opacity=self.fill_opacity,
            is_opacity_by_confidence=self.is_opacity_by_confidence,
            minimum_opacity=self.minimum_opacity,
            draw_order=self.draw_order,
            confidence_threshold=self.confidence_threshold,
        )
