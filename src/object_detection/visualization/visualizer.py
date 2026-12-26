from typing import overload

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array, UInt8Array
from geometry import Box2dConverter, Box2DFormat
from image_drawing import (
    BoxStyle,
    Canvas,
    ChannelOrder,
    Drawer,
    FreeTypeTextRasterizer,
    LabelPlateStyle,
    LabelStyle,
    PillowDrawer,
    StrokeAlignment,
)
from PIL import Image

from ..result import DetectionResult, ImageSize
from .color_mode import ColorMode
from .style import DetectionStyle


class DetectionVisualizer:
    """
    Draws the boxes and labels of detection results, sized relative to the image so they look alike at any
    resolution.

    All outlines are drawn before all labels, so no outline crosses a label, and labels take the positions of
    ``style.label_placement`` around the outlines, more confident detections first, so that labels do not cover each
    other. Boxes are read in whatever format their
    ``geometry.Boxes2D`` holds and converted to corners only for drawing; their coordinates are continuous pixel
    coordinates, where the box ``(0, 0, W, H)`` covers the whole image.
    """

    def __init__(self, style: DetectionStyle | None = None, drawer: Drawer | None = None) -> None:
        """
        Create a visualizer.

        Parameters
        ----------
        style : DetectionStyle | None, optional
            Appearance; None uses ``DetectionStyle()``.
        drawer : image_drawing.Drawer | None, optional
            Rendering backend, e.g. ``DrawingBackend.OPENCV.create_drawer()``; None uses ``PillowDrawer()``.
        """
        self._style: DetectionStyle = DetectionStyle() if style is None else style
        self._drawer: Drawer = PillowDrawer() if drawer is None else drawer
        self._rasterizers: dict[int, FreeTypeTextRasterizer] = {}

    @property
    def style(self) -> DetectionStyle:
        """
        Appearance of the drawn detections.
        """
        return self._style

    @property
    def drawer(self) -> Drawer:
        """
        Rendering backend.
        """
        return self._drawer

    @overload
    def draw(
        self,
        image: Image.Image,
        result: DetectionResult,
        *,
        track_ids: Int64Array | None = None,
        channel_order: None = None,
        is_in_place: bool = False,
    ) -> Image.Image: ...

    @overload
    def draw(
        self,
        image: UInt8Array,
        result: DetectionResult,
        *,
        track_ids: Int64Array | None = None,
        channel_order: ChannelOrder,
        is_in_place: bool = False,
    ) -> UInt8Array: ...

    def draw(
        self,
        image: Image.Image | UInt8Array,
        result: DetectionResult,
        *,
        track_ids: Int64Array | None = None,
        channel_order: ChannelOrder | None = None,
        is_in_place: bool = False,
    ) -> Image.Image | UInt8Array:
        """
        Draw a result on an image.

        Parameters
        ----------
        image : PIL.Image.Image | UInt8Array
            PIL image in mode ``RGB``, or ``uint8`` array of shape (H, W, 3), of the size the result refers to.
        result : DetectionResult
            Detections of the image.
        track_ids : Int64Array | None, optional
            Track id of each detection, shape (N,), shown in labels and used by ``ColorMode.BY_INSTANCE``.
        channel_order : image_drawing.ChannelOrder | None, optional
            Channel order of an array image; required for arrays and not accepted for PIL images.
        is_in_place : bool, optional
            Whether to draw into ``image`` instead of returning a new image.

        Returns
        -------
        PIL.Image.Image | UInt8Array
            The drawing, of the kind of ``image``.

        Raises
        ------
        TypeError
            If ``image`` is neither a PIL image nor a ``uint8`` array.
        ValueError
            If ``channel_order`` is missing for an array or given for a PIL image, the image size differs from
            ``result.image_size``, or ``track_ids`` does not hold one id per detection.
        """
        if isinstance(image, Image.Image):
            if channel_order is not None:
                raise ValueError("channel_order applies to array images only; PIL images are RGB.")
            pil_canvas: Canvas[Image.Image] = Canvas.open(image, drawer=self._drawer, is_in_place=is_in_place)
            return self.draw_on(pil_canvas, result, track_ids=track_ids).render()
        if channel_order is None:
            raise ValueError("channel_order is required for array images.")
        array_canvas: Canvas[UInt8Array] = Canvas.open(
            image, channel_order=channel_order, drawer=self._drawer, is_in_place=is_in_place
        )
        return self.draw_on(array_canvas, result, track_ids=track_ids).render()

    def draw_on[ImageT](
        self, canvas: Canvas[ImageT], result: DetectionResult, *, track_ids: Int64Array | None = None
    ) -> Canvas[ImageT]:
        """
        Draw a result on an open canvas, e.g. together with keypoints or masks drawn by other code.

        Parameters
        ----------
        canvas : image_drawing.Canvas[ImageT]
            Canvas over the image the result refers to.
        result : DetectionResult
            Detections of the image.
        track_ids : Int64Array | None, optional
            Track id of each detection, shape (N,), shown in labels and used by ``ColorMode.BY_INSTANCE``.

        Returns
        -------
        image_drawing.Canvas[ImageT]
            ``canvas``, for chaining.

        Raises
        ------
        ValueError
            If the canvas size differs from ``result.image_size`` or ``track_ids`` does not hold one id per
            detection.
        """
        image_size: ImageSize = result.image_size
        if (canvas.width, canvas.height) != (image_size.width, image_size.height):
            raise ValueError(
                f"canvas size ({canvas.width}, {canvas.height}) differs from the result's image size "
                + f"({image_size.width}, {image_size.height})."
            )
        if track_ids is not None and (track_ids.shape != (len(result),) or track_ids.dtype.kind not in "iu"):
            raise ValueError(f"track_ids must be integers of shape ({len(result)},). got {track_ids.shape}")
        style: DetectionStyle = self._style
        confidences: Float64Array = np.asarray(result.confidences, dtype=np.float64)
        selected: Int64Array = np.flatnonzero(confidences >= style.confidence_threshold).astype(np.int64)
        if len(selected) == 0:
            return canvas
        # Only the drawn rows are converted, and not at all when the boxes already hold corners.
        corners: Float64Array = np.asarray(
            Box2dConverter.convert_format(result.boxes.value[selected], result.box_format, Box2DFormat.XYXY),
            dtype=np.float64,
        ).reshape(-1, 4)
        confidences = confidences[selected]
        widths: Float64Array = corners[:, 2] - corners[:, 0]
        heights: Float64Array = corners[:, 3] - corners[:, 1]
        order: Int64Array = style.draw_order.order(widths * heights, confidences)
        selected, corners, confidences = selected[order], corners[order], confidences[order]
        widths, heights = widths[order], heights[order]
        selected_track_ids: Int64Array | None = None if track_ids is None else track_ids.astype(np.int64)[selected]
        colors: UInt8Array = self._colors(result.class_indices[selected], selected, selected_track_ids)
        pixels: Int64Array = self._pixel_boxes(corners, image_size)
        line_widths: Int64Array = style.line_width.pixels(image_size, widths, heights)
        self._draw_boxes(canvas, pixels, line_widths, confidences, colors)
        names: tuple[str, ...] = result.label_set.names
        class_names: list[str] = [names[index] for index in result.class_indices[selected].tolist()]
        texts: list[str] = style.label_format.texts(class_names, confidences, selected_track_ids)
        self._draw_labels(canvas, texts, pixels, line_widths, widths, heights, colors, confidences)
        return canvas

    def _colors(self, class_indices: Int64Array, positions: Int64Array, track_ids: Int64Array | None) -> UInt8Array:
        style: DetectionStyle = self._style
        match style.color_mode:
            case ColorMode.BY_CLASS:
                return style.palette.colors_of(class_indices)
            case ColorMode.BY_INSTANCE:
                return style.palette.colors_of(positions if track_ids is None else track_ids)
            case ColorMode.SINGLE:
                single: UInt8Array = np.array(style.single_color.to_rgb_int.value, dtype=np.uint8)
                return np.tile(single, (len(positions), 1))

    @staticmethod
    def _pixel_boxes(corners: Float64Array, image_size: ImageSize) -> Int64Array:
        # Continuous corners to inclusive pixel bounds: the box [x0, x1) covers the pixels whose centers x + 0.5 lie
        # in it, so (0, 0, W, H) covers columns 0 to W - 1 and rows 0 to H - 1.
        starts: Float64Array = np.floor(corners[:, :2] + 0.5)
        stops: Float64Array = np.maximum(np.floor(corners[:, 2:] + 0.5) - 1.0, starts)
        bounds: Float64Array = np.concatenate([starts, stops], axis=1)
        limits: Float64Array = np.array([image_size.width - 1, image_size.height - 1] * 2, dtype=np.float64)
        return np.clip(bounds, 0.0, limits).astype(np.int64)

    def _opacities(self, confidences: Float64Array) -> Float64Array:
        style: DetectionStyle = self._style
        if not style.is_opacity_by_confidence:
            return np.ones(len(confidences), dtype=np.float64)
        clipped: Float64Array = np.clip(confidences, 0.0, 1.0)
        return style.minimum_opacity + (1.0 - style.minimum_opacity) * clipped

    def _draw_boxes[ImageT](
        self,
        canvas: Canvas[ImageT],
        pixels: Int64Array,
        line_widths: Int64Array,
        confidences: Float64Array,
        colors: UInt8Array,
    ) -> None:
        style: DetectionStyle = self._style
        opacities: Float64Array = self._opacities(confidences)
        # One call per run of equal sizes and opacities keeps the drawing order while batching the common case.
        for run in self._runs(np.stack([line_widths.astype(np.float64), opacities], axis=1)):
            opacity: float = float(opacities[run.start])
            box_style: BoxStyle = BoxStyle(
                thickness=int(line_widths[run.start]),
                alignment=style.stroke_alignment,
                opacity=opacity,
                fill_opacity=style.fill_opacity * opacity,
            )
            canvas.draw_boxes(pixels[run].astype(np.float64), box_style, colors=colors[run])

    def _draw_labels[ImageT](
        self,
        canvas: Canvas[ImageT],
        texts: list[str],
        pixels: Int64Array,
        line_widths: Int64Array,
        widths: Float64Array,
        heights: Float64Array,
        colors: UInt8Array,
        confidences: Float64Array,
    ) -> None:
        if not any(texts):
            return
        style: DetectionStyle = self._style
        image_size: ImageSize = ImageSize(width=canvas.width, height=canvas.height)
        font_sizes: Int64Array = style.font_size.pixels(image_size, widths, heights)
        horizontal_paddings: Int64Array = style.horizontal_padding.pixels(image_size, widths, heights)
        vertical_paddings: Int64Array = style.vertical_padding.pixels(image_size, widths, heights)
        match style.stroke_alignment:
            case StrokeAlignment.CENTER:
                outward: Int64Array = line_widths // 2
            case StrokeAlignment.INSIDE:
                outward = np.zeros_like(line_widths)
            case StrokeAlignment.OUTSIDE:
                outward = line_widths
        # Placing labels around the outline's outer bounds makes each plate flush with its outline.
        outer_boxes: Float64Array = (
            pixels + np.concatenate([-outward[:, np.newaxis], outward[:, np.newaxis]], axis=1).repeat(2, axis=1)
        ).astype(np.float64)
        text_colors: UInt8Array = style.text_color.for_backgrounds(colors)
        keys: Float64Array = np.stack([font_sizes, horizontal_paddings, vertical_paddings], axis=1).astype(np.float64)
        # One call per label size places those labels by confidence; labels of earlier calls stay on the canvas for
        # later ones to avoid, so labels of every size stay clear of each other.
        _, groups = np.unique(keys, axis=0, return_inverse=True)
        for group in range(int(groups.max()) + 1):
            members: Int64Array = np.flatnonzero(groups.reshape(-1) == group).astype(np.int64)
            member_list: list[int] = members.tolist()
            first: int = member_list[0]
            label_style: LabelStyle = LabelStyle(
                rasterizer=self._rasterizer(int(font_sizes[first])),
                plate=LabelPlateStyle(
                    opacity=style.plate_opacity,
                    horizontal_padding=int(horizontal_paddings[first]),
                    vertical_padding=int(vertical_paddings[first]),
                ),
                box_placement=style.label_placement,
            )
            canvas.draw_box_labels(
                [texts[member] for member in member_list],
                outer_boxes[members],
                label_style,
                plate_colors=colors[members],
                text_colors=text_colors[members],
                priorities=confidences[members],
            )

    def _rasterizer(self, size: int) -> FreeTypeTextRasterizer:
        # Fonts are loaded once per rasterizer, so rasterizers are kept per font size.
        if size not in self._rasterizers:
            self._rasterizers[size] = FreeTypeTextRasterizer(
                size=size, font_path=self._style.font_path, font_index=self._style.font_index
            )
        return self._rasterizers[size]

    @staticmethod
    def _runs(keys: Float64Array) -> list[slice]:
        """
        Slices of consecutive rows with equal keys, shape (N, K) to runs covering ``range(N)`` in order.
        """
        if len(keys) == 0:
            return []
        is_boundary: BoolArray = (keys[1:] != keys[:-1]).any(axis=1)
        starts: list[int] = [0, *(np.flatnonzero(is_boundary) + 1).tolist()]
        stops: list[int] = [*starts[1:], len(keys)]
        return [slice(start, stop) for start, stop in zip(starts, stops, strict=True)]
