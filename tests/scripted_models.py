from collections.abc import Mapping
from pathlib import Path
from typing import override

import torch
from inference_engine import Array, ModelRuntime, OnnxExporter


class ScriptedModel(ModelRuntime):
    """
    Model that returns given outputs, one row of them per image, and keeps the inputs it was run on.
    """

    def __init__(self, outputs: Mapping[str, torch.Tensor]) -> None:
        self.outputs: dict[str, torch.Tensor] = dict(outputs)
        self.received: list[torch.Tensor] = []

    @property
    @override
    def input_names(self) -> tuple[str, ...]:
        return ("images",)

    @property
    @override
    def output_names(self) -> tuple[str, ...]:
        return tuple(self.outputs)

    @override
    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        first: int = sum(len(images) for images in self.received)
        images: torch.Tensor = torch.from_numpy(inputs["images"].copy())
        self.received.append(images)
        return {name: values[first : first + len(images)].numpy() for name, values in self.outputs.items()}


class ScriptedModule(torch.nn.Module):
    """
    ``ScriptedModel`` as a module that can be exported; the images only take part with weight 0.
    """

    def __init__(self, outputs: Mapping[str, torch.Tensor]) -> None:
        super().__init__()
        self.outputs: tuple[torch.Tensor, ...] = tuple(outputs.values())

    @override
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        zero: torch.Tensor = images.mean() * 0.0
        return tuple(values + zero.to(values.dtype) for values in self.outputs)


def export_scripted(outputs: Mapping[str, torch.Tensor], image_shape: tuple[int, int, int], path: Path) -> None:
    """
    Write an ONNX file with a fixed batch, like the published ones, that returns the given outputs, a row per image.
    """
    images: torch.Tensor = torch.zeros(len(next(iter(outputs.values()))), *image_shape)
    OnnxExporter().export(ScriptedModule(outputs), {"images": images}, list(outputs), dynamic_axes={}, path=path)
