from dataclasses import dataclass
from typing import ClassVar, cast

from ...labels import CheckpointLabelMap, DatasetLabelSet
from ...options import DetectorBackend
from .checkpoint_source import CheckpointSource
from .class_scoring import ClassScoring


@dataclass(frozen=True)
class CheckpointConfig:
    """
    The fields of a checkpoint's ``config.json`` a detector is built from, read without loading its weights.

    Attributes
    ----------
    model_type : str
        Architecture of the checkpoint.
    id2label : dict[int, str]
        Label of every classifier column.
    use_focal_loss : bool | None
        Whether an RT-DETR or D-FINE checkpoint was trained with a sigmoid focal loss; None when the configuration
        does not say.
    """

    SOFTMAX_BACKENDS: ClassVar[frozenset[DetectorBackend]] = frozenset({DetectorBackend.DETR, DetectorBackend.YOLOS})

    model_type: str
    id2label: dict[int, str]
    use_focal_loss: bool | None

    @classmethod
    def read(cls, source: CheckpointSource) -> "CheckpointConfig":
        """
        Read the configuration of a checkpoint or export directory.

        Parameters
        ----------
        source : CheckpointSource
            Hub repository or local directory holding ``config.json``.

        Returns
        -------
        CheckpointConfig
            Fields of its ``config.json``.

        Raises
        ------
        OSError
            If the configuration cannot be found.
        ValueError
            If it lacks a ``model_type`` or an ``id2label`` of string labels keyed by integers.
        """
        weights_path: str = source.location
        values: dict[str, object] = source.config_values()
        model_type: object = values.get("model_type")
        raw_id2label: object = values.get("id2label")
        use_focal_loss: object = values.get("use_focal_loss")
        if not isinstance(model_type, str):
            raise ValueError(f"the configuration of {weights_path} has no model_type.")
        if not isinstance(raw_id2label, dict) or not raw_id2label:
            raise ValueError(f"the configuration of {weights_path} has no id2label.")
        id2label: dict[int, str] = {}
        for key, label in cast(dict[object, object], raw_id2label).items():
            if not isinstance(label, str) or not str(key).isdigit():
                raise ValueError(f"id2label of {weights_path} must map integers to strings. got {key!r}: {label!r}")
            id2label[int(str(key))] = label
        return cls(
            model_type=model_type,
            id2label=id2label,
            use_focal_loss=use_focal_loss if isinstance(use_focal_loss, bool) else None,
        )

    def validate(self, backend: DetectorBackend) -> None:
        """
        Check that the checkpoint belongs to a backend.

        Parameters
        ----------
        backend : DetectorBackend
            Backend of the settings naming the checkpoint.

        Raises
        ------
        ValueError
            If the checkpoint has another architecture.
        """
        if self.model_type != backend.model_type:
            raise ValueError(
                f"the checkpoint has model_type {self.model_type!r}. {backend} needs {backend.model_type!r}."
            )

    def class_scoring(self, backend: DetectorBackend) -> ClassScoring:
        """
        How the classifier of the checkpoint scores classes.

        Parameters
        ----------
        backend : DetectorBackend
            Backend of the checkpoint.

        Returns
        -------
        ClassScoring
            ``SOFTMAX_WITH_NO_OBJECT`` for DETR and YOLOS, ``SIGMOID`` for the focal-loss families.

        Raises
        ------
        ValueError
            If an RT-DETR, RT-DETRv2 or D-FINE checkpoint was trained without focal loss, whose scores have no
            reference post-processing.
        """
        if backend in self.SOFTMAX_BACKENDS:
            return ClassScoring.SOFTMAX_WITH_NO_OBJECT
        if self.use_focal_loss is False:
            raise ValueError(
                f"{backend} checkpoints trained without focal loss (use_focal_loss false) are unsupported."
            )
        return ClassScoring.SIGMOID

    def label_map(self, dataset_label_set: DatasetLabelSet | None, label_set_name: str) -> CheckpointLabelMap:
        """
        Map the classifier columns onto a dataset's label set, or onto the checkpoint's own classes.

        Parameters
        ----------
        dataset_label_set : DatasetLabelSet | None
            Dataset the checkpoint was trained on; None takes ``id2label`` as the label set.
        label_set_name : str
            Name of the label set built from ``id2label``, e.g. the checkpoint path.

        Returns
        -------
        CheckpointLabelMap
            Validated mapping.

        Raises
        ------
        ValueError
            If the labels do not match the dataset's label set.
        """
        if dataset_label_set is None:
            return CheckpointLabelMap.for_checkpoint(self.id2label, label_set_name)
        return CheckpointLabelMap.for_dataset(self.id2label, dataset_label_set.label_set)
