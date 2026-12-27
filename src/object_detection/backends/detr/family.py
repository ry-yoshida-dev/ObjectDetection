from enum import StrEnum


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
    def model_type(self) -> str:
        """
        ``model_type`` of the checkpoint configurations of the family.

        Returns
        -------
        str
            Identifier in ``config.json``; the value of the member, except ``"dab-detr"``.
        """
        match self:
            case DetrFamily.DAB_DETR:
                return "dab-detr"
            case (
                DetrFamily.D_FINE
                | DetrFamily.RF_DETR
                | DetrFamily.RT_DETR
                | DetrFamily.RT_DETR_V2
                | DetrFamily.LW_DETR
                | DetrFamily.DETR
                | DetrFamily.DEFORMABLE_DETR
                | DetrFamily.CONDITIONAL_DETR
                | DetrFamily.YOLOS
            ):
                return self.value
