from enum import StrEnum


class DetectorBackend(StrEnum):
    """
    Detector family, the architecture a checkpoint must have.

    Every family is a DETR-style set predictor run through Hugging Face ``transformers``: each object query yields one
    box and a score per class, without non-maximum suppression. Checkpoint-specific values (weights, thresholds, label
    set) live in the YAML presets; the processor settings are read from each checkpoint.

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
            case DetectorBackend.DAB_DETR:
                return "dab-detr"
            case (
                DetectorBackend.D_FINE
                | DetectorBackend.RF_DETR
                | DetectorBackend.RT_DETR
                | DetectorBackend.RT_DETR_V2
                | DetectorBackend.LW_DETR
                | DetectorBackend.DETR
                | DetectorBackend.DEFORMABLE_DETR
                | DetectorBackend.CONDITIONAL_DETR
                | DetectorBackend.YOLOS
            ):
                return self.value
