from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dataclass_initializer import DataclassInitializer
from inference_engine import RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader

from .backends import DetectorBackend, DetectorParameters
from .classes import DatasetClassSet
from .post_processing import PostProcessing
from .weights import DETECTION_WEIGHTS

if TYPE_CHECKING:
    from .detector import ObjectDetector


@dataclass(frozen=True, kw_only=True)
class DetectorSettings(RuntimeSettings):
    """
    Everything needed to load and run a detector: the ``detector`` section of a configuration.

    ``backend`` chooses the implementation and ``parameters`` holds what only that backend needs, such as
    ``{family: d_fine}`` for ``detr``; they build the backend's parameter dataclass, and two settings are equal when
    those are. Every other field means the same for every backend. ``device``, ``precision``, ``runtime``,
    ``onnx_runtime``, ``triton_url`` and ``triton_protocol`` are the fields of ``RuntimeSettings``.

    Attributes
    ----------
    backend : DetectorBackend
        Implementation that runs the model, written by value.
    parameters : dict[str, object | None]
        Fields of the backend's parameter dataclass, as the section writes them; missing ones take their defaults.
    weights : str
        Name of ``DETECTION_WEIGHTS`` weights, downloaded at their pinned version and verified, or other weights in a
        form the backend takes, such as a local directory; its parameter dataclass says which.
    weights_license : License | None
        License of weights the catalog does not declare, written by its SPDX identifier, e.g. ``Apache-2.0``; None
        checks them as undeclared. Catalog weights declare their own, so it must be None for them; for an export, it
        applies to the weights the export was made from.
    dataset_class_set : DatasetClassSet | None
        Classes of a public dataset the model was trained on, in which detections are reported; None is for models
        trained on other classes, whose names come from the weights or, where these hold none, from ``parameters``.
    post_processing : PostProcessing
        Threshold, number of detections and classes.
    batch_size : int
        Most images per forward pass.
    backend_parameters : DetectorParameters
        The parameter dataclass built from ``parameters`` and compared in their place; not a field of the section.

    Raises
    ------
    TypeError
        If a parameter has a value of another type.
    ValueError
        If ``weights`` is blank, ``weights_license`` is given for catalog weights, ``batch_size`` is not positive, a
        parameter is unknown, missing or invalid, the backend cannot run these settings, or a field of
        ``RuntimeSettings`` is invalid.
    """

    backend: DetectorBackend
    parameters: dict[str, object | None] = field(default_factory=dict, compare=False)
    weights: str
    weights_license: License | None = None
    dataset_class_set: DatasetClassSet | None = None
    post_processing: PostProcessing = field(default_factory=PostProcessing)
    batch_size: int = 8
    backend_parameters: DetectorParameters = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights.strip():
            raise ValueError("weights must not be blank.")
        if self.is_catalog_weights and self.weights_license is not None:
            raise ValueError(
                f"{self.weights} is catalog weights, which declare their own licensing; "
                + "weights_license is for other weights."
            )
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")
        parameters: DetectorParameters = DataclassInitializer.build(self.backend.parameters_type, self.parameters)
        object.__setattr__(self, "backend_parameters", parameters)
        parameters.check(self)

    @property
    def is_catalog_weights(self) -> bool:
        """
        Whether ``weights`` names weights of ``DETECTION_WEIGHTS``.

        Returns
        -------
        bool
            True for a name or repository id of the catalog.
        """
        return self.weights in DETECTION_WEIGHTS

    def build(self, model_downloader: ModelDownloader | None = None) -> "ObjectDetector":
        """
        Load the detector of these settings.

        The intended use is checked first, before anything is downloaded, against the licensing of the weights: their
        license combined with the terms of their training datasets for catalog weights, ``weights_license`` or else
        ``license_kit.UNDECLARED_LICENSE`` for any other. For an export, the use is checked for the weights it was
        made from.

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
        KeyError
            If ``post_processing`` names an unknown class.
        ValueError
            If the weights belong to another model than the parameters say, their classes do not match
            ``dataset_class_set``, or an export was made for another runtime.
        OSError
            If the weights cannot be found.
        """
        return self.backend_parameters.build_detector(
            self, ModelDownloader() if model_downloader is None else model_downloader
        )
