"""
DETR checkpoints published by Facebook AI Research, trained on COCO.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import License

from ..checkpoint_licensing import CheckpointLicensing
from ..checkpoint_origin import CheckpointOrigin
from ..training_dataset import TrainingDataset

DETR_ORIGIN: CheckpointOrigin = CheckpointOrigin(
    authors="Nicolas Carion et al., Facebook AI Research",
    project_url="https://github.com/facebookresearch/detr",
    paper_url="https://arxiv.org/abs/2005.12872",
)

DETR_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="facebook/detr-resnet-50",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="facebook/detr-resnet-101",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=DETR_ORIGIN,
    ),
)
