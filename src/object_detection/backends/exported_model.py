from dataclasses import dataclass, replace
from pathlib import Path

from image_tools import ImageSize
from inference_engine import ModelRuntime, RuntimeKind
from license_kit import LicenseExpression
from model_downloader import DownloadedModel, ModelDownloader

from ..settings.detector import DetectorSettings
from .fixed_batch_runtime import FixedBatchRuntime
from .onnx_image_input import OnnxImageInput
from .weights import DETECTION_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class ExportedModel:
    """
    A network opened from an ONNX file by ONNX Runtime, or served by Triton, with the license of its weights.

    Attributes
    ----------
    runtime : ModelRuntime
        The network, whose only input is the images.
    license : LicenseExpression
        License of the weights.
    settings : DetectorSettings
        Settings to run it with: those it was opened with, whose ``batch_size`` is lowered to the batch of a file that
        takes no more images at once.

    Raises
    ------
    ValueError
        If the network takes more than one input.
    """

    runtime: ModelRuntime
    license: LicenseExpression
    settings: DetectorSettings

    def __post_init__(self) -> None:
        if len(self.runtime.input_names) != 1:
            raise ValueError(f"the model must take images as its only input. got {self.runtime.input_names}")

    @classmethod
    def open(
        cls,
        settings: DetectorSettings,
        model_downloader: ModelDownloader,
        input_size: ImageSize,
        triton_model_name: str | None,
    ) -> "ExportedModel":
        """
        Open the ONNX file ``settings.weights`` names, or the model of the Triton server, after checking the use.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``runtime`` ``ONNX`` or ``TRITON``.
        model_downloader : ModelDownloader
            Downloader with its use policy.
        input_size : ImageSize
            Size of the images the model will be given.
        triton_model_name : str | None
            Name of the model on the Triton server, which only ``TRITON`` needs.

        Returns
        -------
        ExportedModel
            Opened network.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If ``runtime`` is ``PYTORCH``, or ``TRITON`` without ``triton_model_name``, or the ONNX file takes images of
            another size.
        FileNotFoundError
            If ``settings.weights.name`` is neither catalog weights nor a file.
        """
        match settings.execution.runtime:
            case RuntimeKind.PYTORCH:
                raise ValueError("exported models run in ONNX Runtime or Triton, not PyTorch.")
            case RuntimeKind.TRITON:
                if triton_model_name is None:
                    raise ValueError("runtime triton needs the name of the model on the server.")
                license: LicenseExpression = model_downloader.check_use(DETECTION_WEIGHTS, settings.weights)
                return cls(
                    runtime=settings.execution.open_model(Path(), triton_model_name), license=license, settings=settings
                )
            case RuntimeKind.ONNX:
                file: DownloadedModel = model_downloader.resolve(DETECTION_WEIGHTS, settings.weights)
                # Opened first, since without the extra onnx this tells how to install it.
                runtime: ModelRuntime = settings.execution.open_model(file.weights_path.parent, file.weights_path.name)
                images: OnnxImageInput = OnnxImageInput.read(file.weights_path)
                images.check_size(input_size)
                batch_size: int = settings.execution.batch_size
                if images.batch_size is not None:
                    batch_size = min(batch_size, images.batch_size)
                    runtime = FixedBatchRuntime(model=runtime, batch_size=images.batch_size)
                return cls(
                    runtime=runtime,
                    license=file.license,
                    settings=replace(settings, execution=replace(settings.execution, batch_size=batch_size)),
                )
