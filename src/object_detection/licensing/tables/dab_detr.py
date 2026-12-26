"""
DAB-DETR checkpoint published by IDEA Research, trained on COCO.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import License

from ..checkpoint_licensing import CheckpointLicensing
from ..checkpoint_origin import CheckpointOrigin
from ..training_dataset import TrainingDataset

DAB_DETR_ORIGIN: CheckpointOrigin = CheckpointOrigin(
    authors="Shilong Liu et al., IDEA Research",
    project_url="https://github.com/IDEA-Research/DAB-DETR",
    paper_url="https://arxiv.org/abs/2201.12329",
)

DAB_DETR_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="IDEA-Research/dab-detr-resnet-50",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=DAB_DETR_ORIGIN,
    ),
)
