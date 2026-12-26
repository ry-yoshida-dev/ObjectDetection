import numpy as np
import pytest
from image_container import ChannelOrder, ImageContainer
from PIL import Image

from object_detection.images import RgbConversion


def test_rgb_images_pass_through() -> None:
    image: Image.Image = Image.new("RGB", (4, 3), (1, 2, 3))
    assert RgbConversion.convert(image) is image


def test_transparency_is_composited_over_white() -> None:
    image: Image.Image = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
    assert RgbConversion.convert(image).getpixel((0, 0)) == (255, 255, 255)


def test_gray_images_become_rgb() -> None:
    converted: Image.Image = RgbConversion.convert(Image.new("L", (2, 2), 7))
    assert (converted.mode, converted.getpixel((1, 1))) == ("RGB", (7, 7, 7))


def test_containers_are_converted_by_their_channel_order() -> None:
    bgr: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]] = np.zeros((2, 3, 3), dtype=np.uint8)
    bgr[..., 0] = 255
    container = ImageContainer.register(image=bgr, channel_order=ChannelOrder.BGR)
    converted: Image.Image = RgbConversion.convert(container)
    assert converted.size == (3, 2)
    assert converted.getpixel((0, 0)) == (0, 0, 255)


def test_high_bit_depth_is_rejected() -> None:
    with pytest.raises(ValueError, match="high-bit-depth"):
        RgbConversion.convert(Image.fromarray(np.zeros((2, 2), dtype=np.uint16)))
