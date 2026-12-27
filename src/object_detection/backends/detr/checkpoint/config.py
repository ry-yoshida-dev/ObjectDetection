from dataclasses import dataclass
from typing import ClassVar, cast

from model_loader.transformers import TransformersLoader
from transformers import (
    ConditionalDetrForObjectDetection,
    DabDetrForObjectDetection,
    DeformableDetrForObjectDetection,
    DetrForObjectDetection,
    DFineForObjectDetection,
    LwDetrForObjectDetection,
    PreTrainedModel,
    RfDetrForObjectDetection,
    RTDetrForObjectDetection,
    RTDetrV2ForObjectDetection,
    YolosForObjectDetection,
)

from ....classes import DatasetClassSet
from ..class_scoring import DetrClassScoring
from ..family import DetrFamily
from .label_columns import DetrLabelColumns


@dataclass(frozen=True)
class DetrCheckpointConfig:
    """
    The fields of a checkpoint's ``config.json`` that ``DetrDetector`` needs, read and checked before the weights are
    loaded.

    Attributes
    ----------
    family : DetrFamily
        Family of the checkpoint, from its ``model_type``.
    id2label : dict[int, str]
        Label of every classifier column.
    is_focal_loss_used : bool | None
        Whether an RT-DETR or D-FINE checkpoint was trained with a sigmoid focal loss; None when the configuration
        does not say.
    """

    SOFTMAX_FAMILIES: ClassVar[frozenset[DetrFamily]] = frozenset({DetrFamily.DETR, DetrFamily.YOLOS})

    family: DetrFamily
    id2label: dict[int, str]
    is_focal_loss_used: bool | None

    @classmethod
    def read(cls, loader: TransformersLoader) -> "DetrCheckpointConfig":
        """
        Read the configuration of a checkpoint or export directory.

        Parameters
        ----------
        loader : TransformersLoader
            Loader of the Hub repository or local directory holding ``config.json``.

        Returns
        -------
        DetrCheckpointConfig
            Fields of its ``config.json``.

        Raises
        ------
        OSError
            If the configuration cannot be found.
        ValueError
            If its ``model_type`` is of no ``DetrFamily``, or it has no ``id2label`` of string labels keyed by
            integers.
        """
        location: str = loader.location
        values: dict[str, object] = loader.load_configuration()
        model_type: object = values.get("model_type")
        raw_id2label: object = values.get("id2label")
        use_focal_loss: object = values.get("use_focal_loss")
        if not isinstance(model_type, str):
            raise ValueError(f"the configuration of {location} has no model_type.")
        families: dict[str, DetrFamily] = {family.model_type: family for family in DetrFamily}
        if model_type not in families:
            raise ValueError(f"the configuration of {location} has model_type {model_type!r}, not one of {[*families]}")
        if not isinstance(raw_id2label, dict) or not raw_id2label:
            raise ValueError(f"the configuration of {location} has no id2label.")
        id2label: dict[int, str] = {}
        for key, label in cast(dict[object, object], raw_id2label).items():
            if not isinstance(label, str) or not str(key).isdigit():
                raise ValueError(f"id2label of {location} must map integers to strings. got {key!r}: {label!r}")
            id2label[int(str(key))] = label
        return cls(
            family=families[model_type],
            id2label=id2label,
            is_focal_loss_used=use_focal_loss if isinstance(use_focal_loss, bool) else None,
        )

    def validate(self, family: DetrFamily) -> None:
        """
        Check that the checkpoint belongs to a family.

        Parameters
        ----------
        family : DetrFamily
            Family the settings name.

        Raises
        ------
        ValueError
            If the checkpoint is of another family.
        """
        if self.family is not family:
            raise ValueError(f"the checkpoint is of the family {self.family}, not {family}.")

    def model_class(self) -> type[PreTrainedModel]:
        """
        Find the ``transformers`` class that loads the weights of the checkpoint.

        Returns
        -------
        type[PreTrainedModel]
            Object detection model of the family.
        """
        match self.family:
            case DetrFamily.D_FINE:
                return DFineForObjectDetection
            case DetrFamily.RF_DETR:
                return RfDetrForObjectDetection
            case DetrFamily.RT_DETR:
                return RTDetrForObjectDetection
            case DetrFamily.RT_DETR_V2:
                return RTDetrV2ForObjectDetection
            case DetrFamily.LW_DETR:
                return LwDetrForObjectDetection
            case DetrFamily.DETR:
                return DetrForObjectDetection
            case DetrFamily.DEFORMABLE_DETR:
                return DeformableDetrForObjectDetection
            case DetrFamily.CONDITIONAL_DETR:
                return ConditionalDetrForObjectDetection
            case DetrFamily.DAB_DETR:
                return DabDetrForObjectDetection
            case DetrFamily.YOLOS:
                return YolosForObjectDetection

    def class_scoring(self) -> DetrClassScoring:
        """
        How the classifier of the checkpoint scores classes.

        Returns
        -------
        DetrClassScoring
            ``SOFTMAX_WITH_NO_OBJECT`` for DETR and YOLOS, ``SIGMOID`` for the focal-loss families.

        Raises
        ------
        ValueError
            If an RT-DETR, RT-DETRv2 or D-FINE checkpoint was trained without focal loss, whose scores have no
            reference post-processing.
        """
        if self.family in self.SOFTMAX_FAMILIES:
            return DetrClassScoring.SOFTMAX_WITH_NO_OBJECT
        if self.is_focal_loss_used is False:
            raise ValueError(
                f"{self.family} checkpoints trained without focal loss (use_focal_loss false) are unsupported."
            )
        return DetrClassScoring.SIGMOID

    def label_columns(self, dataset: DatasetClassSet | None) -> DetrLabelColumns:
        """
        Find the class of every classifier column.

        Parameters
        ----------
        dataset : DatasetClassSet | None
            Dataset the checkpoint was trained on; None takes the labels of ``id2label`` as its own classes.

        Returns
        -------
        DetrLabelColumns
            Class of every column.

        Raises
        ------
        ValueError
            If the labels do not match the classes of the dataset.
        """
        if dataset is None:
            return DetrLabelColumns.for_custom_classes(self.id2label)
        return DetrLabelColumns.for_dataset(self.id2label, dataset)
