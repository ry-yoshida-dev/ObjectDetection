import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

from color import CategoricalPalette, ColorContainer, ColorType, PalettePreset, ReadableTextColor
from color.container import RGB_INT
from image_drawing import BoxLabelPlacement, StrokeAlignment

from .color_mode import ColorMode
from .draw_order import DrawOrder
from .label_format import LabelFormat
from .reference_length import ReferenceLength
from .scaled_length import ScaledLength


@dataclass(frozen=True)
class DetectionStyle:
    """
    Appearance of drawn detections, independent of the image resolution.

    Line width, font size and label padding are ratios of a reference length (the image diagonal by default) clamped
    to legible pixel ranges, so one style gives the same look on a thumbnail and on a 4K frame. Labels sit on a plate
    in the box color, flush with the outline's top-left corner by default; ``label_placement`` lists the other
    corners they move to, inside or around the box, so that they leave the image and each other uncovered.

    Attributes
    ----------
    line_width : ScaledLength
        Width of the box outlines; 0 pixels draws none.
    font_size : ScaledLength
        Font size (em height) of the labels.
    horizontal_padding : ScaledLength
        Space between the text and the left and right plate edges.
    vertical_padding : ScaledLength
        Space between the text and the top and bottom plate edges.
    stroke_alignment : StrokeAlignment
        Side of the box edges the outline is drawn on; ``INSIDE`` keeps outlines of boxes touching the image border
        whole and never covers neighbouring pixels.
    color_mode : ColorMode
        What decides each detection's color.
    palette : color.CategoricalPalette
        Colors of the ``BY_CLASS`` and ``BY_INSTANCE`` modes.
    single_color : ColorContainer[ColorType]
        Color of every detection in the ``SINGLE`` mode.
    label_format : LabelFormat
        Parts of the label text.
    text_color : color.ReadableTextColor
        Dark and light text colors, chosen per plate by contrast.
    label_placement : image_drawing.BoxLabelPlacement
        Positions around each outline the label may take, the most preferred first, and how labels avoid each
        other; more confident detections get the better positions.
    font_path : pathlib.Path | None
        TrueType or OpenType font of the labels, or None for Pillow's bundled font, which has no CJK glyphs.
    font_index : int
        Face to load from a font collection such as a ``.ttc`` file.
    plate_opacity : float
        Weight of the label plates in ``[0, 1]``; 0 draws text without plates.
    fill_opacity : float
        Weight of the translucent box fill in ``[0, 1]``; 0 draws no fill.
    is_opacity_by_confidence : bool
        Whether outlines and fills fade with lower confidence; labels stay opaque for legibility.
    minimum_opacity : float
        Outline opacity at confidence 0 when fading by confidence; it rises linearly to 1 at confidence 1.
    draw_order : DrawOrder
        Order the detections are drawn in.
    confidence_threshold : float
        Detections less confident than this are not drawn.

    Raises
    ------
    ValueError
        If an opacity or ``confidence_threshold`` is outside ``[0, 1]``, or ``font_index`` is negative.
    FileNotFoundError
        If ``font_path`` does not exist.
    """

    line_width: ScaledLength = ScaledLength(ratio=0.0016, minimum=2)
    font_size: ScaledLength = ScaledLength(ratio=0.0105, minimum=12)
    horizontal_padding: ScaledLength = ScaledLength(ratio=0.003, minimum=3)
    vertical_padding: ScaledLength = ScaledLength(ratio=0.0012, minimum=1)
    stroke_alignment: StrokeAlignment = StrokeAlignment.INSIDE
    color_mode: ColorMode = ColorMode.BY_CLASS
    palette: CategoricalPalette = field(default_factory=lambda: CategoricalPalette.from_preset(PalettePreset.VIVID))
    single_color: ColorContainer[ColorType] = RGB_INT(value=(0, 194, 255))
    label_format: LabelFormat = LabelFormat()
    text_color: ReadableTextColor = ReadableTextColor()
    label_placement: BoxLabelPlacement = BoxLabelPlacement()
    font_path: Path | None = None
    font_index: int = 0
    plate_opacity: float = 1.0
    fill_opacity: float = 0.0
    is_opacity_by_confidence: bool = False
    minimum_opacity: float = 0.3
    draw_order: DrawOrder = DrawOrder.LARGEST_FIRST
    confidence_threshold: float = 0.0

    def __post_init__(self) -> None:
        opacities: tuple[float, ...] = (self.plate_opacity, self.fill_opacity, self.minimum_opacity)
        if not all(0.0 <= opacity <= 1.0 for opacity in opacities):
            raise ValueError(f"plate_opacity, fill_opacity and minimum_opacity must be in [0, 1]. got {opacities}")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(f"confidence_threshold must be in [0, 1]. got {self.confidence_threshold}")
        if self.font_index < 0:
            raise ValueError(f"font_index must not be negative. got {self.font_index}")
        if self.font_path is not None and not self.font_path.is_file():
            raise FileNotFoundError(f"font file not found: {self.font_path}")

    @classmethod
    def filled(cls) -> "DetectionStyle":
        """
        Build the default look with a translucent fill tinting each box, for sparse scenes and presentations.

        Returns
        -------
        DetectionStyle
            The preset.
        """
        return cls(fill_opacity=0.18)

    @classmethod
    def bold(cls) -> "DetectionStyle":
        """
        Build thicker outlines and larger labels, for small displays and video watched from a distance.

        Returns
        -------
        DetectionStyle
            The preset.
        """
        return cls(
            line_width=ScaledLength(ratio=0.0025, minimum=3),
            font_size=ScaledLength(ratio=0.015, minimum=14),
            horizontal_padding=ScaledLength(ratio=0.004, minimum=4),
            vertical_padding=ScaledLength(ratio=0.0016, minimum=2),
        )

    @classmethod
    def minimal(cls) -> "DetectionStyle":
        """
        Build thin outlines and small class-name-only labels, for crowded scenes.

        Returns
        -------
        DetectionStyle
            The preset.
        """
        return cls(
            line_width=ScaledLength(ratio=0.0009, minimum=1),
            font_size=ScaledLength(ratio=0.008, minimum=10),
            horizontal_padding=ScaledLength(ratio=0.002, minimum=2),
            vertical_padding=ScaledLength(ratio=0.0006, minimum=0),
            label_format=LabelFormat(is_confidence_shown=False),
        )

    @classmethod
    def per_box(cls) -> "DetectionStyle":
        """
        Build outlines scaled with each box, so near, large objects stand out; labels keep one image-relative size.

        Returns
        -------
        DetectionStyle
            The preset.
        """
        return cls(line_width=ScaledLength(ratio=0.012, minimum=2, reference=ReferenceLength.BOX_SHORT_SIDE))

    def with_font(self, font_path: Path, font_index: int = 0) -> "DetectionStyle":
        """
        Copy the style with another label font, e.g. a CJK font for Japanese class names.

        Parameters
        ----------
        font_path : pathlib.Path
            TrueType or OpenType font file.
        font_index : int, optional
            Face to load from a font collection.

        Returns
        -------
        DetectionStyle
            The style with the font.
        """
        return dataclasses.replace(self, font_path=font_path, font_index=font_index)
