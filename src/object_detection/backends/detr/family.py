from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedConfig, PreTrainedModel


class DetrFamily(StrEnum):
    """
    Model families the ``detr`` backend runs, each the architecture a ``transformers`` checkpoint must have.

    In every family each object query yields one box and a score per class, without non-maximum suppression, so one
    implementation runs them all.

    Attributes
    ----------
    D_FINE : str
        D-FINE (Peng et al., 2024), real-time, sigmoid class scores.
    RF_DETR : str
        RF-DETR (Robinson et al., 2025), real-time with a DINOv2 backbone, sigmoid class scores.
    RT_DETR : str
        RT-DETR (Zhao et al., 2023), real-time, sigmoid class scores.
    RT_DETR_V2 : str
        RT-DETRv2 (Lv et al., 2024), real-time, sigmoid class scores.
    LW_DETR : str
        LW-DETR (Chen et al., 2024), real-time with a ViT backbone, sigmoid class scores.
    DETR : str
        DETR (Carion et al., 2020), softmax class scores with a no-object class.
    DEFORMABLE_DETR : str
        Deformable DETR (Zhu et al., 2020), sigmoid class scores.
    CONDITIONAL_DETR : str
        Conditional DETR (Meng et al., 2021), sigmoid class scores.
    DAB_DETR : str
        DAB-DETR (Liu et al., 2022), sigmoid class scores.
    YOLOS : str
        YOLOS (Fang et al., 2021), a plain ViT detector, softmax class scores with a no-object class.
    """

    D_FINE = "d_fine"
    RF_DETR = "rf_detr"
    RT_DETR = "rt_detr"
    RT_DETR_V2 = "rt_detr_v2"
    LW_DETR = "lw_detr"
    DETR = "detr"
    DEFORMABLE_DETR = "deformable_detr"
    CONDITIONAL_DETR = "conditional_detr"
    DAB_DETR = "dab_detr"
    YOLOS = "yolos"

    @property
    def model_class(self) -> type[PreTrainedModel]:
        """
        The ``transformers`` class that loads the weights of the family, importing the models of this family only.

        Returns
        -------
        type[PreTrainedModel]
            Object detection model of the family.
        """
        match self:
            case DetrFamily.D_FINE:
                from transformers import DFineForObjectDetection

                return DFineForObjectDetection
            case DetrFamily.RF_DETR:
                from transformers import RfDetrForObjectDetection

                return RfDetrForObjectDetection
            case DetrFamily.RT_DETR:
                from transformers import RTDetrForObjectDetection

                return RTDetrForObjectDetection
            case DetrFamily.RT_DETR_V2:
                from transformers import RTDetrV2ForObjectDetection

                return RTDetrV2ForObjectDetection
            case DetrFamily.LW_DETR:
                from transformers import LwDetrForObjectDetection

                return LwDetrForObjectDetection
            case DetrFamily.DETR:
                from transformers import DetrForObjectDetection

                return DetrForObjectDetection
            case DetrFamily.DEFORMABLE_DETR:
                from transformers import DeformableDetrForObjectDetection

                return DeformableDetrForObjectDetection
            case DetrFamily.CONDITIONAL_DETR:
                from transformers import ConditionalDetrForObjectDetection

                return ConditionalDetrForObjectDetection
            case DetrFamily.DAB_DETR:
                from transformers import DabDetrForObjectDetection

                return DabDetrForObjectDetection
            case DetrFamily.YOLOS:
                from transformers import YolosForObjectDetection

                return YolosForObjectDetection

    @property
    def is_softmax_scored(self) -> bool:
        """
        Whether the classifier scores classes by a softmax with a trailing no-object class, not by a sigmoid each.

        Returns
        -------
        bool
            True for DETR and YOLOS.
        """
        return self in (DetrFamily.DETR, DetrFamily.YOLOS)

    def check_configuration(self, configuration: Mapping[str, object]) -> None:
        """
        Reject a checkpoint this family cannot run, before its weights are loaded.

        Parameters
        ----------
        configuration : Mapping[str, object]
            The ``config.json`` of the checkpoint.

        Raises
        ------
        ValueError
            If the checkpoint is of another architecture, or was trained without the focal loss that sigmoid scores
            need, for which there is no reference post-processing.
        """
        model_type: object = configuration.get("model_type")
        config_class: type[PreTrainedConfig] | None = self.model_class.config_class
        if config_class is None or model_type != config_class.model_type:
            raise ValueError(f"the checkpoint has model_type {model_type!r}, which is not of the family {self}.")
        if not self.is_softmax_scored and configuration.get("use_focal_loss") is False:
            raise ValueError(f"{self} checkpoints trained without focal loss (use_focal_loss false) are unsupported.")
