"""
YOLOS checkpoints published by HUST Vision Lab, trained on COCO.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import License

from ..checkpoint_licensing import CheckpointLicensing
from ..checkpoint_origin import CheckpointOrigin
from ..training_dataset import TrainingDataset

YOLOS_ORIGIN: CheckpointOrigin = CheckpointOrigin(
    authors="Yuxin Fang et al., Huazhong University of Science and Technology",
    project_url="https://github.com/hustvl/YOLOS",
    paper_url="https://arxiv.org/abs/2106.00666",
)

YOLOS_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="hustvl/yolos-tiny",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=YOLOS_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="hustvl/yolos-small",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=YOLOS_ORIGIN,
    ),
)
