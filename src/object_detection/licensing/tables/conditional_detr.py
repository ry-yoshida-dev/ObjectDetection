"""
Conditional DETR checkpoint published by Microsoft, trained on COCO.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import License

from ..checkpoint_licensing import CheckpointLicensing
from ..checkpoint_origin import CheckpointOrigin
from ..training_dataset import TrainingDataset

CONDITIONAL_DETR_ORIGIN: CheckpointOrigin = CheckpointOrigin(
    authors="Depu Meng et al., Microsoft Research Asia",
    project_url="https://github.com/Atten4Vis/ConditionalDETR",
    paper_url="https://arxiv.org/abs/2108.06152",
)

CONDITIONAL_DETR_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="microsoft/conditional-detr-resnet-50",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=CONDITIONAL_DETR_ORIGIN,
    ),
)
