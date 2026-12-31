from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import override

import torch
from array_type import Int64Array
from geometry import Box2DFormat, Boxes2D
from image_tools import ContentPosition, ImageSize, PaddedResizer, SizeRounding
from inference_engine import ModelRuntime, TorchDevicePlacement, TorchModelRuntime
from license_kit import LicenseExpression
from model_downloader import DownloadedModel, ModelDownloader
from model_loader import StateDictLoader
from PIL import Image

from ...classes import ClassSet
from ...postprocessing import BoxRestorer, DetectionSelector
from ...results.tensors import PaddedDetectionTensors
from ...settings.detector import DetectorSettings
from ...settings.post_processing import PostProcessing
from ..detector import ObjectDetector
from ..exported_model import ExportedModel
from ..weights import DETECTION_WEIGHTS
from .grid import YoloxGrid
from .network import YoloxNetwork
from .parameters import YoloxParameters


@dataclass(frozen=True, eq=False, kw_only=True)
class YoloxDetector(ObjectDetector):
    """
    Detector of the ``yolox`` backend: a checkpoint in PyTorch, or an ONNX file in ONNX Runtime or Triton.

    Images are resized and boxes read as ``preproc`` and ``demo_postprocess`` of the YOLOX repository define them. A
    grid cell reports its best class only, with the product of objectness and class score as confidence.

    Attributes
    ----------
    parameters : YoloxParameters
        Parameters of the settings.
    model : ModelRuntime
        The network, from images of shape (B, 3, ``input_height``, ``input_width``) to the predictions of every cell.
    """

    parameters: YoloxParameters
    model: ModelRuntime

    @property
    @override
    def device(self) -> torch.device:
        """
        Device of the model.

        Returns
        -------
        torch.device
            Where the images are resized and the model takes them.
        """
        return self.model.tensor_device

    @classmethod
    def load(cls, settings: DetectorSettings, model_downloader: ModelDownloader) -> "YoloxDetector":
        """
        Load the checkpoint or ONNX file ``settings.weights`` names, or open the model of the Triton server.

        The use is checked before anything is downloaded. Checkpoints are read without running code from them.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``backend: yolox``.
        model_downloader : ModelDownloader
            Downloader with its use policy.

        Returns
        -------
        YoloxDetector
            Loaded detector.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the backend cannot run the settings, the checkpoint has another architecture or number of classes, or the
            ONNX file another input size.
        FileNotFoundError
            If ``settings.weights.name`` is neither catalog weights nor a file.
        """
        parameters: YoloxParameters = YoloxParameters.from_settings(settings)
        class_set: ClassSet = parameters.class_set(settings)
        model: ModelRuntime
        license: LicenseExpression
        if parameters.architecture is None:
            exported: ExportedModel = ExportedModel.open(
                settings, model_downloader, parameters.input_size, parameters.triton_model_name
            )
            model, license, settings = exported.runtime, exported.license, exported.settings
        else:
            checkpoint: DownloadedModel = model_downloader.resolve(DETECTION_WEIGHTS, settings.weights)
            license = checkpoint.license
            model = TorchModelRuntime(
                YoloxNetwork.from_state(
                    StateDictLoader(state_key="model").load(checkpoint.weights_path),
                    parameters.architecture,
                    len(class_set),
                ),
                TorchDevicePlacement(settings.execution.device, settings.execution.precision),
                YoloxNetwork.INPUT_NAMES,
                YoloxNetwork.OUTPUT_NAMES,
            )
        return cls(settings=settings, class_set=class_set, parameters=parameters, model=model, license=license)

    @override
    def _detect_mini_batch(
        self,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> PaddedDetectionTensors:
        inputs: torch.Tensor = self._resizer.resize_batch(images, device=self.device).float()
        (predictions,) = self.model.run_tensors(
            {self.model.input_names[0]: self.parameters.pixel_format.from_rgb(inputs)}
        ).values()
        return DetectionSelector(
            nms_iou_threshold=self.parameters.nms_iou_threshold,
            is_nms_class_agnostic=self.parameters.is_nms_class_agnostic,
        ).select(self._candidates(predictions, image_sizes), post_processing, class_indices)

    @cached_property
    def _resizer(self) -> PaddedResizer:
        return PaddedResizer(
            size=self.parameters.input_size,
            border_value=114.0,
            position=ContentPosition.TOP_LEFT,
            rounding=SizeRounding.CUT_OFF,
            is_rounding_compensated=False,
        )

    def _candidates(self, predictions: torch.Tensor, image_sizes: Sequence[ImageSize]) -> PaddedDetectionTensors:
        grid: YoloxGrid = YoloxGrid(self.parameters.input_size)
        expected: tuple[int, int] = (grid.cell_count, 5 + len(self.class_set))
        if predictions.ndim != 3 or tuple(predictions.shape[1:]) != expected:
            raise ValueError(
                f"for {self.parameters.input_size} and {len(self.class_set)} classes the model must return shape "
                + f"(B, {expected[0]}, {expected[1]}). got {tuple(predictions.shape)}"
            )
        # Decoded in float32: half precision is too coarse for pixel coordinates.
        values: torch.Tensor = predictions.float()
        class_scores, classes = values[..., 5:].max(2)
        confidences: torch.Tensor = values[..., 4] * class_scores
        return PaddedDetectionTensors(
            boxes=BoxRestorer(resizer=self._resizer).restore(
                Boxes2D(grid.decode(values[..., :4]), Box2DFormat.CXCYWH), image_sizes
            ),
            confidences=confidences,
            class_indices=classes,
            class_set=self.class_set,
            image_sizes=tuple(image_sizes),
            is_valid=torch.ones_like(confidences, dtype=torch.bool),
        )
