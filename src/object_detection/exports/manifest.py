from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from inference_engine import ExportManifestFile, RuntimeKind

from ..options import DetectorBackend


@dataclass(frozen=True, kw_only=True)
class DetectorExportManifest:
    """
    What an export directory holds besides its graph, configuration and processor, saved as ``MANIFEST_FILE``.

    Attributes
    ----------
    backend : DetectorBackend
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
    TRITON_REPOSITORY_DIRECTORY: ClassVar[str] = ExportManifestFile.TRITON_REPOSITORY_DIRECTORY

    backend: DetectorBackend
    source_weights: str
    runtime: RuntimeKind
    detector: str

    def __post_init__(self) -> None:
        ExportManifestFile.require_graphs(self.runtime, {"detector": self.detector})

    @classmethod
    def read(cls, directory: Path) -> "DetectorExportManifest":
        """
        Read the manifest of an export directory.

        Parameters
        ----------
        directory : Path
            Export directory.

        Returns
        -------
        DetectorExportManifest
            Recorded manifest.

        Raises
        ------
        FileNotFoundError
            If the directory has no manifest.
        KeyError
            If a value is missing.
        TypeError
            If a value has the wrong type.
        ValueError
            If an enum value is unknown or a value is invalid.
        """
        document: ExportManifestFile = ExportManifestFile.read(directory, cls.MANIFEST_FILE, "detector")
        return cls(
            backend=document.enum("backend", DetectorBackend),
            source_weights=document.string("source_weights"),
            runtime=document.enum("runtime", RuntimeKind),
            detector=document.string("detector"),
        )

    def write(self, directory: Path) -> None:
        """
        Save the manifest into an export directory.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        """
        ExportManifestFile.write(directory, self.MANIFEST_FILE, self)
