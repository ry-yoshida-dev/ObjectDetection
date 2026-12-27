from dataclasses import dataclass
from pathlib import Path

from inference_engine import ModelRuntime, RuntimeKind
from license_kit import LicenseExpression
from model_downloader import DownloadedModel, ModelDownloader

from ..settings.detector import DetectorSettings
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

    Raises
    ------
    ValueError
        If the network takes more than one input.
    """

    runtime: ModelRuntime
    license: LicenseExpression

    def __post_init__(self) -> None:
        if len(self.runtime.input_names) != 1:
            raise ValueError(f"the model must take images as its only input. got {self.runtime.input_names}")

    @classmethod
    def open(
        cls, settings: DetectorSettings, model_downloader: ModelDownloader, triton_model_name: str | None
    ) -> "ExportedModel":
        """
        Open the ONNX file ``settings.weights`` names, or the model of the Triton server, after checking the use.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``runtime`` ``ONNX`` or ``TRITON``.
        model_downloader : ModelDownloader
            Downloader with its use policy.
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
            If ``runtime`` is ``PYTORCH``, or ``TRITON`` without ``triton_model_name``.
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
                return cls(runtime=settings.execution.open_model(Path(), triton_model_name), license=license)
            case RuntimeKind.ONNX:
                file: DownloadedModel = model_downloader.resolve(DETECTION_WEIGHTS, settings.weights)
                return cls(
                    runtime=settings.execution.open_model(file.path.parent, file.path.name), license=file.license
                )
