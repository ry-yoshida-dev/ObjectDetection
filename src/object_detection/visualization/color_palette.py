from dataclasses import dataclass
from functools import cached_property

import numpy as np
from array_type import Int64Array, UInt8Array
from color import ColorContainer, ColorType

# Saturated mid-lightness hues, ordered so that neighbouring entries (e.g. COCO person, bicycle, car) differ in hue.
_VIVID_HEX: tuple[str, ...] = (
    "#ff3b5c",
    "#00c2a8",
    "#ffb000",
    "#3d7bff",
    "#a35bff",
    "#7ed321",
    "#ff7a1a",
    "#00b8f0",
    "#ff4fc2",
    "#2ec95c",
    "#ffd23f",
    "#6c63ff",
    "#e8453c",
    "#14d4d4",
    "#c77dff",
    "#9bcb3c",
    "#ff8f70",
    "#4c9aff",
    "#f2545b",
    "#3ccf91",
)
# Okabe and Ito (2008), distinguishable with every common color vision deficiency; black is left out for plates.
_COLORBLIND_SAFE_HEX: tuple[str, ...] = ("#e69f00", "#56b4e9", "#009e73", "#f0e442", "#0072b2", "#d55e00", "#cc79a7")


@dataclass(frozen=True)
class ColorPalette:
    """
    Ordered colors assigned to integer keys, such as class indices or track ids, the same way on every call.

    Attributes
    ----------
    colors : tuple[ColorContainer[ColorType], ...]
        Colors in key order; key ``k`` gets ``colors[k % len(colors)]``.

    Raises
    ------
    ValueError
        If ``colors`` is empty.
    """

    colors: tuple[ColorContainer[ColorType], ...]

    def __post_init__(self) -> None:
        if not self.colors:
            raise ValueError("a palette needs at least one color.")

    @classmethod
    def from_hex(cls, hex_colors: tuple[str, ...]) -> "ColorPalette":
        """
        Build a palette from hex strings.

        Parameters
        ----------
        hex_colors : tuple[str, ...]
            Colors such as ``"#ff8000"``.

        Returns
        -------
        ColorPalette
            The palette.
        """
        return cls(colors=tuple(ColorContainer.register(hex_color) for hex_color in hex_colors))

    @classmethod
    def vivid(cls) -> "ColorPalette":
        """
        Build twenty saturated colors that stand out on photographs; the default.

        Returns
        -------
        ColorPalette
            The palette.
        """
        return cls.from_hex(_VIVID_HEX)

    @classmethod
    def colorblind_safe(cls) -> "ColorPalette":
        """
        Build the seven chromatic Okabe-Ito colors, distinguishable with color vision deficiencies.

        Returns
        -------
        ColorPalette
            The palette.
        """
        return cls.from_hex(_COLORBLIND_SAFE_HEX)

    @cached_property
    def rgb(self) -> UInt8Array:
        """
        The colors as an RGB array.

        Returns
        -------
        UInt8Array
            Colors, shape (len(colors), 3).
        """
        return np.array([color.to_rgb_int.value for color in self.colors], dtype=np.uint8).reshape(-1, 3)

    def colors_of(self, keys: Int64Array) -> UInt8Array:
        """
        Look up the color of each key.

        Parameters
        ----------
        keys : Int64Array
            Integer keys, shape (N,); negative keys wrap around like positive ones.

        Returns
        -------
        UInt8Array
            RGB colors, shape (N, 3).
        """
        return self.rgb[np.mod(keys, len(self.colors))]
