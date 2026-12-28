from pathlib import Path
from typing import overload

import numpy as np
from array_type import Float64Array, Int64Array, UInt8Array
from image_drawing import (
    BoxStyle,
    Canvas,
    ChannelOrder,
    Drawer,
    FreeTypeTextRasterizer,
    LabelPlateStyle,
    LabelStyle,
    PillowDrawer,
)
from image_tools import ImageSize
from PIL import Image

from ..results.arrays import DetectionResult
from .style import ColorMode, DetectionStyle


class DetectionVisualizer:
    """
    Draws the boxes and labels of detection results, sized relative to the image so they look alike at any
    resolution.

    All outlines are drawn before all labels, so no outline crosses a label, and labels take the positions of
    ``style.label_placement`` around the outlines, more confident detections first, so that labels do not cover each
    other. Boxes are read in whatever format their ``geometry.Boxes2D`` holds and converted to corners only for
    drawing; their coordinates are continuous pixel coordinates, where the box ``(0, 0, W, H)`` covers the whole
    image.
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
        # Sizes and paddings are given per label; the rasterizer keeps the font of every size it was asked for.
        self._label_style: LabelStyle = LabelStyle(
            rasterizer=FreeTypeTextRasterizer(
                font_path=None if self._style.font_path is None else Path(self._style.font_path),
                font_index=self._style.font_index,
            ),
            plate=LabelPlateStyle(opacity=self._style.plate_opacity),
            box_placement=self._style.label_placement,
        )
        self._box_style: BoxStyle = BoxStyle(
            alignment=self._style.stroke_alignment, fill_opacity=self._style.fill_opacity
        )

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
        channel_order: None = None,
        is_in_place: bool = False,
    ) -> Image.Image: ...

    @overload
    def draw(
        self,
        image: UInt8Array,
        result: DetectionResult,
        *,
        channel_order: ChannelOrder,
        is_in_place: bool = False,
    ) -> UInt8Array: ...

    def draw(
        self,
        image: Image.Image | UInt8Array,
        result: DetectionResult,
        *,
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
            If ``channel_order`` is missing for an array or given for a PIL image, or the image size differs from
            ``result.image_size``.
        """
        if isinstance(image, Image.Image):
            if channel_order is not None:
                raise ValueError("channel_order applies to array images only; PIL images are RGB.")
            pil_canvas: Canvas[Image.Image] = Canvas.open(image, drawer=self._drawer, is_in_place=is_in_place)
            return self.draw_on(pil_canvas, result).render()
        if channel_order is None:
            raise ValueError("channel_order is required for array images.")
        array_canvas: Canvas[UInt8Array] = Canvas.open(
            image, channel_order=channel_order, drawer=self._drawer, is_in_place=is_in_place
        )
        return self.draw_on(array_canvas, result).render()

    def draw_on[ImageT](self, canvas: Canvas[ImageT], result: DetectionResult) -> Canvas[ImageT]:
        """
        Draw a result on an open canvas, e.g. together with keypoints or masks drawn by other code.

        Parameters
        ----------
        canvas : image_drawing.Canvas[ImageT]
            Canvas over the image the result refers to.
        result : DetectionResult
            Detections of the image.

        Returns
        -------
        image_drawing.Canvas[ImageT]
            ``canvas``, for chaining.

        Raises
        ------
        ValueError
            If the canvas size differs from ``result.image_size``.
        """
        image_size: ImageSize = result.image_size
        if (canvas.width, canvas.height) != (image_size.width, image_size.height):
            raise ValueError(
                f"canvas size ({canvas.width}, {canvas.height}) differs from the result's image size "
                + f"({image_size.width}, {image_size.height})."
            )
        if len(result) == 0:
            return canvas
        style: DetectionStyle = self._style
        corners: Float64Array = result.xyxy
        confidences: Float64Array = result.confidences
        widths: Float64Array = corners[:, 2] - corners[:, 0]
        heights: Float64Array = corners[:, 3] - corners[:, 1]
        order: Int64Array = style.draw_order.order(widths * heights, confidences)
        corners, confidences, widths, heights = corners[order], confidences[order], widths[order], heights[order]
        class_indices: Int64Array = result.class_indices[order]
        colors: UInt8Array = self._colors(class_indices, order)
        pixels: Int64Array = self._pixel_boxes(corners, image_size)
        line_widths: Int64Array = style.line_width.box_pixels(canvas.width, canvas.height, widths, heights)
        canvas.draw_boxes(
            pixels, self._box_style, colors=colors, thicknesses=line_widths, opacities=self._opacities(confidences)
        )
        labels: tuple[str, ...] = result.class_set.labels()
        class_names: list[str] = [labels[index] for index in class_indices.tolist()]
        texts: list[str] = style.label_format.texts(class_names, confidences)
        if not any(texts):
            return canvas
        # Placing labels around the outline's outer bounds makes each plate flush with its outline.
        canvas.draw_box_labels(
            texts,
            self._box_style.outer_bounds(pixels, thicknesses=line_widths),
            self._label_style,
            plate_colors=colors,
            text_colors=style.text_color.for_backgrounds(colors),
            priorities=confidences,
            text_sizes=style.font_size.box_pixels(canvas.width, canvas.height, widths, heights),
            paddings=np.stack(
                [
                    style.horizontal_padding.box_pixels(canvas.width, canvas.height, widths, heights),
                    style.vertical_padding.box_pixels(canvas.width, canvas.height, widths, heights),
                ],
                axis=1,
            ),
        )
        return canvas

    def _colors(self, class_indices: Int64Array, positions: Int64Array) -> UInt8Array:
        style: DetectionStyle = self._style
        match style.color_mode:
            case ColorMode.BY_CLASS:
                return style.palette.colors_of(class_indices)
            case ColorMode.BY_INSTANCE:
                return style.palette.colors_of(positions)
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
