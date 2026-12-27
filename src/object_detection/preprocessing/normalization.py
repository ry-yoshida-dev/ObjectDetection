from dataclasses import dataclass, field

import torch
from inference_engine import DeviceConstant


@dataclass(frozen=True, eq=False, kw_only=True)
class PixelNormalization:
    """
    Turns RGB pixel values into what a network was trained on: ``(value - mean) / standard_deviation`` per channel.

    Attributes
    ----------
    is_bgr : bool
        Whether the network takes the channels in the order blue, green, red.
    mean : tuple[float, float, float]
        Mean of each channel, in the order the network takes them, for values in ``[0, 255]``.
    standard_deviation : tuple[float, float, float]
        Standard deviation of each channel, likewise.

    Raises
    ------
    ValueError
        If a standard deviation is not positive.
    """

    is_bgr: bool
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    standard_deviation: tuple[float, float, float] = (1.0, 1.0, 1.0)
    _mean: DeviceConstant = field(init=False, repr=False)
    _standard_deviation: DeviceConstant = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if min(self.standard_deviation) <= 0:
            raise ValueError(f"standard deviations must be positive. got {self.standard_deviation}")
        object.__setattr__(self, "_mean", DeviceConstant(self.mean, (1, 3, 1, 1)))
        object.__setattr__(self, "_standard_deviation", DeviceConstant(self.standard_deviation, (1, 3, 1, 1)))

    def apply(self, images: torch.Tensor) -> torch.Tensor:
        """
        Normalize images on their device.

        Parameters
        ----------
        images : torch.Tensor
            Floating-point RGB values in ``[0, 255]``, shape (B, 3, H, W).

        Returns
        -------
        torch.Tensor
            Input of the network, of the same shape and type.
        """
        ordered: torch.Tensor = images.flip(1) if self.is_bgr else images
        mean: torch.Tensor = self._mean.on(images.device, images.dtype)
        return (ordered - mean) / self._standard_deviation.on(images.device, images.dtype)
