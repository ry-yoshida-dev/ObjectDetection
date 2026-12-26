from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from hugging_face_account import HubSettings
from inference_engine import RuntimeKind, RuntimeSettings
from license_kit import LicenseExpression, UseAssessment, UsePolicy

from .labels import DatasetLabelSet
from .licensing import UNDECLARED_LICENSE, CheckpointCatalog, CheckpointLicensing
from .options import DetectorBackend, PostProcessing

if TYPE_CHECKING:
    from inference_engine import TritonModelConfig

    from .detector import ObjectDetector


@dataclass(frozen=True, kw_only=True)
class DetectorSettings(RuntimeSettings):
    """
    Everything needed to load and run a detector, identical for every backend.

    The fields map one-to-one onto the ``detector`` section of the YAML presets under ``config/`` (enums written by
    value), read by ``PresetCatalog`` or any dataclass builder. ``device``, ``precision``, ``runtime``,
    ``onnx_providers``, ``triton_url`` and ``triton_protocol`` are the fields of ``RuntimeSettings``.

    Attributes
    ----------
    backend : DetectorBackend
        Detector family the checkpoint must belong to.
    weights_path : str
        Hugging Face Hub model id or local checkpoint directory, in the safetensors format; with ``runtime`` ``ONNX``,
        a directory written by ``export_onnx``, and with ``TRITON``, one written by ``export_triton``.
    revision : str | None
        Branch, tag or commit hash of the Hub repository to load, e.g. a commit to pin the weights; None for
        ``main``. Ignored for local directories.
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
        If ``weights_path`` is blank, ``batch_size`` is not positive, or a field of ``RuntimeSettings`` is invalid.
    """

    backend: DetectorBackend
    weights_path: str
    revision: str | None = None
    dataset_label_set: DatasetLabelSet | None = None
    post_processing: PostProcessing = field(default_factory=PostProcessing)
    batch_size: int = 8

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("revision must not be blank; use None for main.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")

    def build(
        self,
        *,
        hub_settings: HubSettings | None = None,
        use_policy: UsePolicy | None = None,
        licensing: CheckpointLicensing | None = None,
    ) -> "ObjectDetector":
        """
        Load the detector of these settings.

        A ``use_policy`` is checked first, before anything is downloaded or loaded, against ``licensing`` or else the
        licensing the catalog declares for the checkpoint. With ``PYTORCH``, the checkpoint's configuration is then
        checked against ``backend`` and ``dataset_label_set`` before its weights are loaded; only safetensors weights
        are loaded, since pickled ones can run code. With ``ONNX`` and ``TRITON``, the export directory
        ``weights_path`` holds the configuration and processor.

        Parameters
        ----------
        hub_settings : HubSettings | None
            Token, cache directory and offline mode of every download from the Hugging Face Hub; None takes
            ``HubSettings()``: ``HF_TOKEN`` or the stored login, the default cache, online.
        use_policy : UsePolicy | None
            Intended use to check against the checkpoint's licensing; None checks nothing.
        licensing : CheckpointLicensing | None
            Licensing of a checkpoint the catalog does not know, such as your own; None looks it up in
            ``CheckpointCatalog`` and treats an unknown checkpoint as ``UNDECLARED_LICENSE``.

        Returns
        -------
        ObjectDetector
            Loaded detector, whose ``use_assessment`` holds the requirements (attribution, notices) the use brings
            into effect when ``use_policy`` is given.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission ``use_policy`` accepts.
        ValueError
            If the checkpoint has the architecture of another backend, its labels do not match
            ``dataset_label_set``, ``post_processing`` names an unknown class, or an export was made for another
            backend or runtime.
        OSError
            If the checkpoint cannot be found or has no safetensors weights.
        """
        use_assessment: UseAssessment | None = None if use_policy is None else self.check_use(use_policy, licensing)
        if self.runtime is not RuntimeKind.PYTORCH:
            from .exports import DetectorExportLoader

            return DetectorExportLoader.load(self, use_assessment)
        from .backends.detr import DetrDetector

        return DetrDetector.from_checkpoint(
            self, HubSettings() if hub_settings is None else hub_settings, use_assessment
        )

    def declared_licensing(self) -> CheckpointLicensing | None:
        """
        Look up the licensing the catalog declares for the checkpoint of these settings.

        For an export directory, the checkpoint it was exported from is looked up, read from its manifest.

        Returns
        -------
        CheckpointLicensing | None
            Licensing and origin, or None for a checkpoint the catalog does not know.

        Raises
        ------
        FileNotFoundError
            If ``runtime`` is ``ONNX`` or ``TRITON`` and ``weights_path`` holds no export manifest.
        """
        return CheckpointCatalog.licensing_of(self._source_weights_path())

    def check_use(self, use_policy: UsePolicy, licensing: CheckpointLicensing | None = None) -> UseAssessment:
        """
        Check an intended use against the licensing of the checkpoint, without loading anything.

        Parameters
        ----------
        use_policy : UsePolicy
            Intended use and the permissions under which it may go ahead.
        licensing : CheckpointLicensing | None
            Licensing of a checkpoint the catalog does not know; None takes ``declared_licensing()``, and an unknown
            checkpoint is assessed under ``UNDECLARED_LICENSE``, whose every use is unspecified.

        Returns
        -------
        UseAssessment
            Assessment whose requirements, such as attribution, the user must fulfil.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the use with a permission ``use_policy`` accepts.
        """
        declared: CheckpointLicensing | None = self.declared_licensing() if licensing is None else licensing
        expression: LicenseExpression = UNDECLARED_LICENSE if declared is None else declared.license
        return use_policy.check(expression, self._source_weights_path())

    def export_onnx(
        self,
        directory: Path,
        *,
        hub_settings: HubSettings | None = None,
        use_policy: UsePolicy | None = None,
        licensing: CheckpointLicensing | None = None,
    ) -> None:
        """
        Export the checkpoint as an ONNX graph that settings with ``runtime`` ``ONNX`` load.

        The graph is exported in float32 from the CPU, whatever ``device`` and ``precision`` say; the configuration and
        processor are saved next to it. Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        hub_settings : HubSettings | None
            Token, cache directory and offline mode of the download; None takes ``HubSettings()``.
        use_policy : UsePolicy | None
            Intended use of the export, checked before the weights are loaded, as by ``build``.
        licensing : CheckpointLicensing | None
            Licensing of a checkpoint the catalog does not know, as for ``build``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission ``use_policy`` accepts.
        ValueError
            If ``runtime`` is not ``PYTORCH`` or the backend cannot be exported.
        """
        if use_policy is not None:
            self.check_use(use_policy, licensing)
        from .exports import DetectorOnnxExporter

        DetectorOnnxExporter().export(self, directory, HubSettings() if hub_settings is None else hub_settings)

    def export_triton(
        self,
        directory: Path,
        model_name_prefix: str | None = None,
        config: "TritonModelConfig | None" = None,
        *,
        hub_settings: HubSettings | None = None,
        use_policy: UsePolicy | None = None,
        licensing: CheckpointLicensing | None = None,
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
            Prefix of the model name (``<prefix>_detector``); None takes the last component of ``weights_path``.
        config : TritonModelConfig | None
            Server-side batching, instances and TensorRT of the model; None runs every request as sent with ONNX
            Runtime.
        hub_settings : HubSettings | None
            Token, cache directory and offline mode of the download; None takes ``HubSettings()``.
        use_policy : UsePolicy | None
            Intended use of the export, checked before the weights are loaded, as by ``build``.
        licensing : CheckpointLicensing | None
            Licensing of a checkpoint the catalog does not know, as for ``build``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission ``use_policy`` accepts.
        ValueError
            If ``runtime`` is not ``PYTORCH``, the backend cannot be exported, or the model name is not a valid
            directory name.
        """
        if use_policy is not None:
            self.check_use(use_policy, licensing)
        from .exports import DetectorOnnxExporter

        DetectorOnnxExporter().export_triton(
            self, directory, HubSettings() if hub_settings is None else hub_settings, model_name_prefix, config
        )

    def _source_weights_path(self) -> str:
        if self.runtime is RuntimeKind.PYTORCH:
            return self.weights_path
        from .exports import DetectorExportManifest

        return DetectorExportManifest.read(Path(self.weights_path)).source_weights_path
