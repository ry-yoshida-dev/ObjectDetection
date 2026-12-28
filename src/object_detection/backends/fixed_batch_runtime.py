from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

import torch
from inference_engine import Array, ModelRuntime


@dataclass(frozen=True, eq=False, kw_only=True)
class FixedBatchRuntime(ModelRuntime):
    """
    Runs a model that takes a fixed number of images at once on fewer images too.

    The last image is repeated until the batch is full, and what the model returns for the repetitions is dropped.

    Attributes
    ----------
    model : ModelRuntime
        Model whose inputs and outputs have the images as their first axis.
    batch_size : int
        Images the model takes, no more and no fewer.
    """

    model: ModelRuntime
    batch_size: int

    @property
    @override
    def input_names(self) -> tuple[str, ...]:
        """
        Names of the inputs of the model.

        Returns
        -------
        tuple[str, ...]
            Input names in model order.
        """
        return self.model.input_names

    @property
    @override
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the outputs of the model.

        Returns
        -------
        tuple[str, ...]
            Output names in model order.
        """
        return self.model.output_names

    @property
    @override
    def tensor_device(self) -> torch.device:
        """
        Device the model returns tensors on.

        Returns
        -------
        torch.device
            Device of the ``run_tensors`` outputs.
        """
        return self.model.tensor_device

    @override
    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Run the model on at most ``batch_size`` images.

        Parameters
        ----------
        inputs : Mapping[str, torch.Tensor]
            Exactly the inputs of ``input_names``, with the same number of images.

        Returns
        -------
        dict[str, torch.Tensor]
            Every output of ``output_names`` for the given images, on ``tensor_device``.
        """
        image_count: int = max(len(tensor) for tensor in inputs.values())
        repeated: int = self.batch_size - image_count
        if repeated <= 0:
            return self.model.run_tensors(inputs)
        filled: dict[str, torch.Tensor] = {
            name: torch.cat((tensor, tensor[-1:].expand(repeated, *tensor.shape[1:])))
            for name, tensor in inputs.items()
        }
        return {name: values[:image_count] for name, values in self.model.run_tensors(filled).items()}

    @override
    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        outputs: dict[str, torch.Tensor] = self.run_tensors(
            {name: torch.from_numpy(values) for name, values in inputs.items()}
        )
        return {name: self.to_array(values) for name, values in outputs.items()}
