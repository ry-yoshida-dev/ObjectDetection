"""
YOLOS checkpoints published by HUST Vision Lab, trained on COCO.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import DatasetTerms, License, WorkOrigin

from ..checkpoint_licensing import CheckpointLicensing

YOLOS_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Yuxin Fang et al., Huazhong University of Science and Technology",
    project_url="https://github.com/hustvl/YOLOS",
    paper_url="https://arxiv.org/abs/2106.00666",
)

YOLOS_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="hustvl/yolos-tiny",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=YOLOS_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="hustvl/yolos-small",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=YOLOS_ORIGIN,
    ),
)
