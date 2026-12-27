from collections.abc import Sequence
from pathlib import Path

from PIL import Image

from ...engine.results import Results

class YOLO:
    task: str

    def __init__(self, model: str | Path) -> None: ...
    @property
    def names(self) -> dict[int, str]: ...
    def predict(
        self,
        source: Sequence[Image.Image],
        *,
        conf: float,
        iou: float,
        max_det: int,
        classes: list[int] | None,
        imgsz: list[int],
        rect: bool,
        device: str,
        quantize: int | None,
        verbose: bool,
    ) -> list[Results]: ...
