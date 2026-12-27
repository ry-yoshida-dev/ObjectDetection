from model_downloader import ModelDownloader

from ..settings.detector import DetectorSettings
from .detector import ObjectDetector


class DetectorLoader:
    """
    Loads the detector of its settings: a checkpoint run by PyTorch, or a model run by ONNX Runtime or Triton.
    """

    @staticmethod
    def load(settings: DetectorSettings, model_downloader: ModelDownloader | None = None) -> ObjectDetector:
        """
        Load a detector.

        The settings are checked against their backend first, then the intended use, both before anything is
        downloaded. The use is checked against the licensing of the weights: their license combined with the terms of
        their training datasets for catalog weights, ``weights.license`` or else ``license_kit.UNDECLARED_LICENSE`` for
        any other. For an export, the use is checked for the weights it was made from.

        Parameters
        ----------
        settings : DetectorSettings
            Backend, weights, classes, post-processing and how the detector runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings (token source, cache directory, offline mode) and use policy; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ObjectDetector
            Loaded detector, with the license of its weights.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        KeyError
            If ``post_processing`` names an unknown class.
        TypeError
            If a parameter has a value of another type.
        ValueError
            If a parameter is unknown, missing or invalid, the backend cannot run the settings or would ignore one of
            them, a license or a revision is given for catalog weights, which declare their own, the weights belong to
            another model than the parameters say, their classes do not match ``dataset_class_set``, or an export was
            made for another runtime.
        OSError
            If the weights cannot be found.
        """
        return settings.backend.detector_class.load(
            settings, ModelDownloader() if model_downloader is None else model_downloader
        )
