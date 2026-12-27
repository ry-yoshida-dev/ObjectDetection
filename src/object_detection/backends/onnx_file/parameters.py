from dataclasses import dataclass
from typing import Self

from dataclass_initializer import DataclassInitializer
from image_size import ImageSize
from inference_engine import RuntimeKind

from ...classes import ClassSet, CustomClass, CustomClasses
from ...settings.detector import DetectorSettings


@dataclass(frozen=True, kw_only=True)
class OnnxParameters:
    """
    What a published ONNX file does not say about itself, for the backends that run one as it is: the ``parameters``
    section of ``DetectorSettings`` with ``backend: rtmdet``, and part of that with ``backend: yolox``.

    ``weights.name`` of the settings is the name of catalog weights or the path of an ``.onnx`` file. With ``runtime``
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

    @classmethod
    def from_settings(cls, settings: DetectorSettings) -> Self:
        """
        Build the parameters of settings, which must run an ONNX model and say which classes it has.

        Parameters
        ----------
        settings : DetectorSettings
            Settings of the backend.

        Returns
        -------
        Self
            The parameters.

        Raises
        ------
        TypeError
            If a parameter has a value of another type.
        ValueError
            If a parameter is unknown, missing or invalid, ``runtime`` is ``pytorch``, ``triton`` is chosen without
            ``triton_model_name``, or not exactly one of ``dataset_class_set`` and ``class_names`` is given.
        """
        parameters: Self = DataclassInitializer.build(cls, settings.parameters)
        if settings.execution.runtime is RuntimeKind.PYTORCH:
            raise ValueError(f"backend {settings.backend} runs ONNX files; set runtime to onnx or triton.")
        if settings.execution.runtime is RuntimeKind.TRITON and parameters.triton_model_name is None:
            raise ValueError("runtime triton needs triton_model_name in parameters.")
        if (settings.dataset_class_set is None) is not bool(parameters.class_names):
            raise ValueError(
                f"backend {settings.backend} needs either dataset_class_set or class_names in parameters, "
                + "since an ONNX file does not name its classes."
            )
        return parameters

    @property
    def input_size(self) -> ImageSize:
        """
        Size of the images the model takes.

        Returns
        -------
        ImageSize
            ``input_width`` by ``input_height``.
        """
        return ImageSize(width=self.input_width, height=self.input_height)

    def class_set(self, settings: DetectorSettings) -> ClassSet:
        """
        Classes of the model, class ``i`` being its output ``i``.

        Parameters
        ----------
        settings : DetectorSettings
            Settings these parameters are from.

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
