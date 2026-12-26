from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import RuntimeKind, RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader

from .labels import DatasetLabelSet
from .options import DetectorBackend, PostProcessing
from .weights import DETECTION_WEIGHTS

if TYPE_CHECKING:
    from inference_engine import TritonModelConfig

    from .detector import ObjectDetector


@dataclass(frozen=True, kw_only=True)
class DetectorSettings(RuntimeSettings):
    """
    Everything needed to load and run a detector, identical for every backend.

    The fields map one-to-one onto the ``detector`` section of the YAML presets under ``config/`` (enums written by
    value), read by ``PresetCatalog`` or any dataclass builder. ``device``, ``precision``, ``runtime``,
    ``onnx_runtime``, ``triton_url`` and ``triton_protocol`` are the fields of ``RuntimeSettings``.

    Attributes
    ----------
    backend : DetectorBackend
        Detector family the checkpoint must belong to.
    weights : str
        Checkpoint, in the safetensors format: the name of ``DETECTION_WEIGHTS`` weights, e.g. ``"dfine-nano-coco"``,
        or their Hugging Face repository id, downloaded at their pinned revision and verified; a local checkpoint
        directory; or another Hub repository. With ``runtime`` ``ONNX``, a directory written by ``export_onnx``, and
        with ``TRITON``, one written by ``export_triton``.
    weights_license : License | None
        License of weights the catalog does not declare, written by its SPDX identifier, e.g. ``Apache-2.0``; None
        checks them as undeclared. Catalog weights declare their own, so it must be None for them; for an export, it
        applies to the checkpoint the export was made from.
    revision : str | None
        Branch, tag or commit hash of a Hub repository the catalog does not declare; None for ``main``. Catalog weights
        are pinned, so it must be None for them; local directories ignore it.
    dataset_label_set : DatasetLabelSet | None
        Public dataset the checkpoint was trained on, whose label set its outputs are mapped onto and checked against;
        None takes the checkpoint's own ``id2label`` as the label set, for checkpoints trained on other classes.
    post_processing : PostProcessing
        Threshold, number of detections, classes and optional suppression.
    batch_size : int
        Most images per forward pass; images whose processed sizes differ run in separate passes.

    Raises
    ------
    ValueError
        If ``weights`` or ``revision`` is blank, ``weights_license`` or ``revision`` is given for catalog weights,
        ``batch_size`` is not positive, or a field of ``RuntimeSettings`` is invalid.
    """

    backend: DetectorBackend
    weights: str
    weights_license: License | None = None
    revision: str | None = None
    dataset_label_set: DatasetLabelSet | None = None
    post_processing: PostProcessing = field(default_factory=PostProcessing)
    batch_size: int = 8

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights.strip():
            raise ValueError("weights must not be blank.")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("revision must not be blank; use None for main.")
        if self.weights in DETECTION_WEIGHTS and (self.weights_license is not None or self.revision is not None):
            raise ValueError(
                f"{self.weights} is catalog weights, which declare their own licensing and pinned revision; "
                + "weights_license and revision are for other weights."
            )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")

    def build(self, model_downloader: ModelDownloader | None = None) -> "ObjectDetector":
        """
        Load the detector of these settings.

        The intended use is checked first, before anything is downloaded, against the licensing of the checkpoint:
        the weights license combined with the terms of its training datasets for catalog weights, ``weights_license``
        or else ``license_kit.UNDECLARED_LICENSE`` for any other. With ``PYTORCH``, catalog weights are then
        downloaded and verified against their digests, and the checkpoint's configuration is checked against
        ``backend`` and ``dataset_label_set`` before its weights are loaded; only safetensors weights are loaded,
        since pickled ones can run code. With ``ONNX`` and ``TRITON``, the export directory ``weights`` holds the
        configuration and processor, and the use is checked for the checkpoint it was exported from.

        Parameters
        ----------
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings (token source, cache directory, offline mode) and use policy; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ObjectDetector
            Loaded detector, whose ``use_assessment`` holds the requirements (attribution, notices) the use brings
            into effect when the downloader has a use policy.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        ValueError
            If the checkpoint has the architecture of another backend, its labels do not match
            ``dataset_label_set``, ``post_processing`` names an unknown class, or an export was made for another
            backend or runtime.
        OSError
            If the checkpoint cannot be found or has no safetensors weights.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        if self.runtime is not RuntimeKind.PYTORCH:
            from .exports import DetectorExportLoader

            return DetectorExportLoader.load(self, downloader)
        from .backends.detr import DetrDetector

        return DetrDetector.from_checkpoint(self, downloader)

    def export_onnx(self, directory: Path, *, model_downloader: ModelDownloader | None = None) -> None:
        """
        Export the checkpoint as an ONNX graph that settings with ``runtime`` ``ONNX`` load.

        The graph is exported in float32 from the CPU, whatever ``device`` and ``precision`` say; the configuration and
        processor are saved next to it. Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        model_downloader : ModelDownloader | None
            Downloader of the checkpoint, whose use policy is checked before anything is downloaded, as by
            ``build``; None takes ``ModelDownloader()``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        ValueError
            If ``runtime`` is not ``PYTORCH`` or the backend cannot be exported.
        """
        from .exports import DetectorOnnxExporter

        DetectorOnnxExporter().export(
            self, directory, ModelDownloader() if model_downloader is None else model_downloader
        )

    def export_triton(
        self,
        directory: Path,
        model_name_prefix: str | None = None,
        config: "TritonModelConfig | None" = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> None:
        """
        Export the checkpoint as a model of a Triton model repository.

        The graph is exported as by ``export_onnx`` into ``directory/model_repository``, which a Triton server serves
        (``tritonserver --model-repository=...``). ``directory`` keeps the configuration, processor and manifest that
        settings with ``runtime`` ``TRITON`` load, the server being reached at ``triton_url``.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        model_name_prefix : str | None
            Prefix of the model name (``<prefix>_detector``); None takes the last component of ``weights``.
        config : TritonModelConfig | None
            Server-side batching, instances and TensorRT of the model; None runs every request as sent with ONNX
            Runtime.
        model_downloader : ModelDownloader | None
            Downloader of the checkpoint, whose use policy is checked before anything is downloaded, as by
            ``build``; None takes ``ModelDownloader()``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        ValueError
            If ``runtime`` is not ``PYTORCH``, the backend cannot be exported, or the model name is not a valid
            directory name.
        """
        from .exports import DetectorOnnxExporter

        DetectorOnnxExporter().export_triton(
            self,
            directory,
            ModelDownloader() if model_downloader is None else model_downloader,
            model_name_prefix,
            config,
        )
