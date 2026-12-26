"""
RF-DETR checkpoints published by Roboflow. The RF-DETR paper pre-trains its models on Objects365 for 60 epochs before
fine-tuning on COCO; the README releases the Nano to Large detection models under Apache-2.0 (only the ``rfdetr[plus]``
sizes, not listed here, use PML 1.0).

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import License

from ..checkpoint_licensing import CheckpointLicensing
from ..checkpoint_origin import CheckpointOrigin
from ..training_dataset import TrainingDataset

RF_DETR_ORIGIN: CheckpointOrigin = CheckpointOrigin(
    authors="Isaac Robinson et al., Roboflow",
    project_url="https://github.com/roboflow/rf-detr",
    paper_url="https://arxiv.org/abs/2511.09554",
)

RF_DETR_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="Roboflow/rf-detr-nano",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=RF_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="Roboflow/rf-detr-small",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=RF_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="Roboflow/rf-detr-base",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=RF_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="Roboflow/rf-detr-base-2",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=RF_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="Roboflow/rf-detr-medium",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=RF_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="Roboflow/rf-detr-large",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=RF_DETR_ORIGIN,
    ),
)
