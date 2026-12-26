"""
Conditional DETR checkpoint published by Microsoft, trained on COCO.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import DatasetTerms, License, WorkOrigin

from ..checkpoint_licensing import CheckpointLicensing

CONDITIONAL_DETR_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Depu Meng et al., Microsoft Research Asia",
    project_url="https://github.com/Atten4Vis/ConditionalDETR",
    paper_url="https://arxiv.org/abs/2108.06152",
)

CONDITIONAL_DETR_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="microsoft/conditional-detr-resnet-50",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=CONDITIONAL_DETR_ORIGIN,
    ),
)
