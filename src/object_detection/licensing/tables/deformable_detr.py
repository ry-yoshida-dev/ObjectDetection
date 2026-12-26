"""
Deformable DETR checkpoints published by SenseTime, trained on COCO.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import DatasetTerms, License, WorkOrigin

from ..checkpoint_licensing import CheckpointLicensing

DEFORMABLE_DETR_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Xizhou Zhu et al., SenseTime",
    project_url="https://github.com/fundamentalvision/Deformable-DETR",
    paper_url="https://arxiv.org/abs/2010.04159",
)

DEFORMABLE_DETR_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="SenseTime/deformable-detr",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=DEFORMABLE_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="SenseTime/deformable-detr-with-box-refine",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=DEFORMABLE_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="SenseTime/deformable-detr-with-box-refine-two-stage",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=DEFORMABLE_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="SenseTime/deformable-detr-single-scale",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=DEFORMABLE_DETR_ORIGIN,
    ),
)
