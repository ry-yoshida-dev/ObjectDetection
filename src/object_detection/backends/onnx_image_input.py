from dataclasses import dataclass
from pathlib import Path
from typing import Self

from image_tools import ImageSize


@dataclass(frozen=True, kw_only=True)
class OnnxImageInput:
    """
    What an ONNX file says about the images it takes, read without opening the model.

    An export fixes any of these, or leaves it open to be decided by the images. A fixed one is only noticed when the
    model runs, by an error or, in the Ultralytics library, not at all, so the detectors ask here when they are loaded.

    Attributes
    ----------
    file_name : str
        Name of the file, for messages.
    batch_size : int | None
        Images per forward pass; None when open.
    height : int | None
        Height of the images; None when open.
    width : int | None
        Width of the images; None when open.
    """

    file_name: str
    batch_size: int | None
    height: int | None
    width: int | None

    @classmethod
    def read(cls, path: Path) -> Self:
        """
        Read the shape of the first input, which holds the images; old files list their weights after it.

        Parameters
        ----------
        path : Path
            ONNX file.

        Returns
        -------
        Self
            Shape of the images; every side is open when the file does not declare four.
        """
        import onnx

        sides: list[int | None] = [None] * 4
        for images in onnx.load(path, load_external_data=False).graph.input[:1]:
            # An open side has a name or nothing, and 0 as its value; some exporters write -1.
            declared: list[int | None] = [
                side.dim_value if side.dim_value > 0 else None for side in images.type.tensor_type.shape.dim
            ]
            sides = declared if len(declared) == len(sides) else sides
        batch_size, _, height, width = sides
        return cls(file_name=path.name, batch_size=batch_size, height=height, width=width)

    def check_size(self, size: ImageSize) -> None:
        """
        Refuse an input size the file does not take.

        Parameters
        ----------
        size : ImageSize
            Size the images will be resized to.

        Raises
        ------
        ValueError
            If the file has another height or width.
        """
        if self.height not in (None, size.height) or self.width not in (None, size.width):
            raise ValueError(
                f"{self.file_name} only takes images of height {self.height or 'any'} and width {self.width or 'any'}; "
                + f"set input_height and input_width to them. got {size.height} and {size.width}"
            )
