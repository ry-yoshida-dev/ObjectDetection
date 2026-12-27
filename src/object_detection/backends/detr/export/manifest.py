from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest

from ..family import DetrFamily


@dataclass(frozen=True, kw_only=True)
class DetrExportManifest(ExportManifest):
    """
    What ``DetectorExporter`` records next to an exported model, from which ``DetrDetector`` loads it.

    Attributes
    ----------
    family : DetrFamily
        Family of the exported checkpoint.
    source_weights : str
        ``weights`` of the settings the model was exported from: a catalog name, Hub repository or local directory,
        whose licensing a loaded export is assessed against.
    runtime : RuntimeKind
        ``ONNX`` when the model is a file of the directory, ``TRITON`` when it is served by Triton.
    detector : str
        The model: its file name in the directory, or its Triton model name.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or the model name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "detector_export.json"
    EXPORT_KIND: ClassVar[str] = "detector"

    family: DetrFamily
    source_weights: str
    detector: str

    @override
    def recorded_models(self) -> dict[str, str]:
        """
        Name of the model of the export.

        Returns
        -------
        dict[str, str]
            ``detector``, under the role of the same name.
        """
        return {"detector": self.detector}
