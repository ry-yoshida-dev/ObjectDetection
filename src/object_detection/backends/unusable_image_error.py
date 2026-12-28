class UnusableImageError(ValueError):
    """
    Images a detector cannot prepare for its model, e.g. too elongated ones, found before the model runs on any image.

    Attributes
    ----------
    positions : tuple[int, ...]
        Positions of these images in the mini-batch.
    """

    def __init__(self, message: str, positions: tuple[int, ...]) -> None:
        """
        Parameters
        ----------
        message : str
            What is wrong with the images.
        positions : tuple[int, ...]
            Positions of these images in the mini-batch.
        """
        super().__init__(message)
        self.positions: tuple[int, ...] = positions
