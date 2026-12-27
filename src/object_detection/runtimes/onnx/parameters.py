from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from ...backends.parameters import DetectorParameters
from ...classes import ClassSet, CustomClass, CustomClasses

if TYPE_CHECKING:
    from ...settings import DetectorSettings


@dataclass(frozen=True, kw_only=True)
class OnnxParameters(DetectorParameters):
    """
    What a published ONNX file does not say about itself, for the backends that run one as it is.

    ``weights`` of the settings is the name of catalog weights or the path of an ``.onnx`` file. With ``runtime``
    ``triton``, the server holds the file and ``weights`` only names what the intended use is checked for.

    Attributes
    ----------
    input_width : int
        Width of the images the model takes, in pixels.
    input_height : int
        Height of the images the model takes, in pixels.
    class_names : tuple[str, ...]
        Classes of the model in the order it numbers them, for a model trained on its own classes. Empty when
        ``dataset_class_set`` of the settings names the dataset, whose classes the model must number in order.
    triton_model_name : str | None
        Name of the model on the Triton server; needed with ``runtime`` ``triton`` only.

    Raises
    ------
    ValueError
        If the input size is not positive or a class name is blank or repeated.
    """

    input_width: int
    input_height: int
    class_names: tuple[str, ...] = ()
    triton_model_name: str | None = None

    def __post_init__(self) -> None:
        if self.input_width <= 0 or self.input_height <= 0:
            raise ValueError(f"the input size must be positive. got {self.input_width}x{self.input_height}")
        if self.class_names:
            self._custom_classes()

    @override
    def check(self, settings: DetectorSettings) -> None:
        """
        Reject settings that run no ONNX model or do not say which classes it has.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters.

        Raises
        ------
        ValueError
            If ``runtime`` is ``pytorch``, ``triton`` is chosen without ``triton_model_name``, or not exactly one of
            ``dataset_class_set`` and ``class_names`` is given.
        """
        # Imported here because importing object_detection loads these parameters but not inference_engine.
        from inference_engine import RuntimeKind

        if settings.runtime is RuntimeKind.PYTORCH:
            raise ValueError(f"backend {settings.backend} runs ONNX files; set runtime to onnx or triton.")
        if settings.runtime is RuntimeKind.TRITON and self.triton_model_name is None:
            raise ValueError("runtime triton needs triton_model_name in parameters.")
        if (settings.dataset_class_set is None) is not bool(self.class_names):
            raise ValueError(
                f"backend {settings.backend} needs either dataset_class_set or class_names in parameters, "
                + "since an ONNX file does not name its classes."
            )

    def class_set(self, settings: DetectorSettings) -> ClassSet:
        """
        Classes of the model, class ``i`` being its output ``i``.

        Parameters
        ----------
        settings : DetectorSettings
            Settings holding these parameters, already checked.

        Returns
        -------
        ClassSet
            The classes of ``dataset_class_set``, else ``class_names`` numbered from 0.
        """
        if settings.dataset_class_set is not None:
            return settings.dataset_class_set.class_type
        return self._custom_classes()

    def _custom_classes(self) -> CustomClasses:
        return CustomClasses(
            tuple(CustomClass(category_id=index, label=name) for index, name in enumerate(self.class_names))
        )
