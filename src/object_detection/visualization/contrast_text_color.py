from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, UInt8Array
from color import ColorContainer, ColorType
from color.container import RGB_INT


@dataclass(frozen=True)
class ContrastTextColor:
    """
    Picks a dark or a light text color for each plate color.

    Readability is the WCAG 2 contrast ratio between relative luminances. The light color is used whenever its
    contrast reaches ``minimum_light_contrast``, because light text on saturated plates reads as cleaner even where
    dark text would contrast slightly more; otherwise the color with the higher contrast is used, so yellow plates get
    dark text and blue or red plates white text.

    Attributes
    ----------
    dark : ColorContainer[ColorType]
        Text color for light plates.
    light : ColorContainer[ColorType]
        Text color for dark and saturated plates.
    minimum_light_contrast : float
        Contrast ratio from which the light color is preferred; ``21`` always picks the higher contrast.

    Raises
    ------
    ValueError
        If ``minimum_light_contrast`` is outside ``[1, 21]``, the range of WCAG contrast ratios.
    """

    dark: ColorContainer[ColorType] = RGB_INT(value=(20, 20, 24))
    light: ColorContainer[ColorType] = RGB_INT(value=(255, 255, 255))
    minimum_light_contrast: float = 3.0

    def __post_init__(self) -> None:
        if not 1.0 <= self.minimum_light_contrast <= 21.0:
            raise ValueError(f"minimum_light_contrast must be in [1, 21]. got {self.minimum_light_contrast}")

    @staticmethod
    def relative_luminance(colors: UInt8Array) -> Float64Array:
        """
        WCAG 2 relative luminance of sRGB colors.

        Parameters
        ----------
        colors : UInt8Array
            RGB colors, shape (N, 3).

        Returns
        -------
        Float64Array
            Luminance in ``[0, 1]``, shape (N,).
        """
        channels: Float64Array = colors.astype(np.float64) / 255.0
        linear: Float64Array = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
        return linear @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)

    def for_plates(self, plate_colors: UInt8Array) -> UInt8Array:
        """
        Choose the text color for each plate.

        Parameters
        ----------
        plate_colors : UInt8Array
            RGB plate colors, shape (N, 3).

        Returns
        -------
        UInt8Array
            RGB text colors, shape (N, 3).
        """
        dark: UInt8Array = np.array(self.dark.to_rgb_int.value, dtype=np.uint8).reshape(1, 3)
        light: UInt8Array = np.array(self.light.to_rgb_int.value, dtype=np.uint8).reshape(1, 3)
        plate: Float64Array = self.relative_luminance(plate_colors)
        dark_luminance: float = float(self.relative_luminance(dark)[0])
        light_luminance: float = float(self.relative_luminance(light)[0])
        dark_contrast: Float64Array = (np.maximum(plate, dark_luminance) + 0.05) / (
            np.minimum(plate, dark_luminance) + 0.05
        )
        light_contrast: Float64Array = (np.maximum(plate, light_luminance) + 0.05) / (
            np.minimum(plate, light_luminance) + 0.05
        )
        is_dark: BoolArray = (dark_contrast > light_contrast) & (light_contrast < self.minimum_light_contrast)
        return np.where(is_dark[:, np.newaxis], dark, light).astype(np.uint8)
