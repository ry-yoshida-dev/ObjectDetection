from typing import ClassVar

from PIL import Image

from .image_input import ImageInput


class RgbConversion:
    """
    Turns images of any 8-bit mode or channel order into RGB PIL images, the input of every processor.
    """

    HIGH_BIT_DEPTH_MODES: ClassVar[frozenset[str]] = frozenset({"I", "F", "I;16", "I;16L", "I;16B", "I;16N"})
    ALPHA_MODES: ClassVar[frozenset[str]] = frozenset({"RGBA", "LA", "PA", "RGBa", "La"})
    BACKGROUND: ClassVar[tuple[int, int, int, int]] = (255, 255, 255, 255)

    @classmethod
    def convert(cls, image: ImageInput) -> Image.Image:
        """
        Convert an image to RGB, compositing transparency over white.

        Colors under fully transparent pixels are arbitrary, so they must not reach the model.

        Parameters
        ----------
        image : ImageInput
            PIL image of any 8-bit mode, or an ``image_container`` container, converted by its channel order.

        Returns
        -------
        Image.Image
            RGB image; the input itself when it is already an RGB PIL image without transparency.

        Raises
        ------
        ValueError
            If the image has a high bit depth, which PIL would clip instead of scale.
        """
        pil_image: Image.Image = image if isinstance(image, Image.Image) else image.to_PIL()
        if pil_image.mode in cls.HIGH_BIT_DEPTH_MODES:
            raise ValueError(
                f"high-bit-depth images are not supported; scale them to 8 bits. got mode {pil_image.mode}"
            )
        if pil_image.mode in cls.ALPHA_MODES or "transparency" in pil_image.info:
            rgba: Image.Image = pil_image.convert("RGBA")
            return Image.alpha_composite(Image.new("RGBA", rgba.size, cls.BACKGROUND), rgba).convert("RGB")
        return pil_image if pil_image.mode == "RGB" else pil_image.convert("RGB")
