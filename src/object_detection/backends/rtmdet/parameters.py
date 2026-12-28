from dataclasses import dataclass
from typing import Self, override

from inference_engine import RuntimeKind

from ...settings.detector import DetectorSettings
from ..fixed_input_parameters import FixedInputParameters


@dataclass(frozen=True, kw_only=True)
class RtmdetParameters(FixedInputParameters):
    """
    Parameters of RTMDet: the ``parameters`` section of ``DetectorSettings`` with ``backend: rtmdet``.

    ``weights.name`` of the settings is that of catalog weights or the path of an ``end2end.onnx`` of mmdeploy, which
    holds the thresholds of its suppression.
    """

    @classmethod
    @override
    def from_settings(cls, settings: DetectorSettings) -> Self:
        """
        Build the parameters of settings, which must run an exported model.

        Parameters
        ----------
        settings : DetectorSettings
            Settings with ``backend: rtmdet``.

        Returns
        -------
        Self
            The parameters.

        Raises
        ------
        TypeError
            If a parameter has a value of another type.
        ValueError
            As ``FixedInputParameters.from_settings``, or if ``runtime`` is ``pytorch``.
        """
        parameters: Self = super().from_settings(settings)
        if settings.execution.runtime is RuntimeKind.PYTORCH:
            raise ValueError(f"backend {settings.backend} runs ONNX files; set runtime to onnx or triton.")
        return parameters
