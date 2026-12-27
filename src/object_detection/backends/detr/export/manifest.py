from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest

from ..family import DetrFamily


@dataclass(frozen=True, kw_only=True)
class DetrExportManifest(ExportManifest):
    """
    What ``DetrExporter`` records next to an exported graph, from which ``DetrDetector`` loads it.

    Attributes
    ----------
    family : DetrFamily
        Family of the exported checkpoint.
    source_weights : str
        ``weights`` of the settings the graph was exported from: a catalog name, Hub repository or local directory,
        whose licensing a loaded export is assessed against.
    runtime : RuntimeKind
        ``ONNX`` when the graph is a file of the directory, ``TRITON`` when it is served by Triton.
    detector : str
        The graph: its file name in the directory, or its Triton model name.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or the graph name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "detector_export.json"
    EXPORT_KIND: ClassVar[str] = "detector"

    family: DetrFamily
    source_weights: str
    detector: str

    @override
    def recorded_graphs(self) -> dict[str, str]:
        """
        Name of the graph of the export.

        Returns
        -------
        dict[str, str]
            ``detector``, under the role of the same name.
        """
        return {"detector": self.detector}
