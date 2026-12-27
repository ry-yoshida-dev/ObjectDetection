from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from ..backends import DetectorBackend
from ..classes import DatasetClassSet
from .post_processing import PostProcessing


@dataclass(frozen=True, kw_only=True)
class DetectorSettings:
    """
    Everything needed to load and run a detector: the ``detector`` section of a configuration.

    ``backend`` chooses the implementation and ``parameters`` holds what only that backend needs, such as
    ``{family: d_fine}`` for ``detr``. Every other field means the same for every backend. ``DetectorLoader`` loads the
    detector, checking the settings against the backend.

    Attributes
    ----------
    backend : DetectorBackend
        Implementation that runs the model, written by value.
    parameters : dict[str, object | None]
        Fields of the backend's parameter dataclass, as the section writes them; missing ones take their defaults, and
        ``DetectorLoader`` checks them.
    weights : WeightsSettings
        Which weights to load: those of ``DETECTION_WEIGHTS``, downloaded at their pinned version and verified, or
        others in a form the backend takes, such as a local directory; its parameter dataclass says which. For an
        export, ``name`` is its directory and ``license`` that of the weights it was made from.
    dataset_class_set : DatasetClassSet | None
        Classes of a public dataset the model was trained on, in which detections are reported; None is for models
        trained on other classes, whose names come from the weights or, where these hold none, from ``parameters``.
    post_processing : PostProcessing
        Threshold, number of detections and classes.
    execution : RuntimeSettings
        How the detector runs, whatever the model: device, precision, images per forward pass, and PyTorch, ONNX
        Runtime or Triton.
    """

    backend: DetectorBackend
    parameters: dict[str, object | None] = field(default_factory=dict, hash=False)
    weights: WeightsSettings
    dataset_class_set: DatasetClassSet | None = None
    post_processing: PostProcessing = field(default_factory=PostProcessing)
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)
