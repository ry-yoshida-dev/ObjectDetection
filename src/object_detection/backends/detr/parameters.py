from dataclasses import dataclass

from .family import DetrFamily


@dataclass(frozen=True, kw_only=True)
class DetrParameters:
    """
    Parameters of DETR-style detectors: the ``parameters`` section of ``DetectorSettings`` with ``backend: detr``.

    Everything else that differs between checkpoints, such as the input size and the labels of the output columns, is
    read from the checkpoint. ``weights.name`` of the settings is the name or repository id of catalog weights, a local
    checkpoint directory or another Hub repository; with ``runtime`` ``onnx`` or ``triton``, it is a directory
    ``DetectorExporter`` wrote.

    Attributes
    ----------
    family : DetrFamily
        Model family the checkpoint must belong to.
    """

    family: DetrFamily
