"""
LW-DETR checkpoints converted to ``transformers``. Following the LW-DETR paper, ``*_30e_objects365`` are the 30-epoch
Objects365 pre-training and ``*_60e_coco`` are those fine-tuned on COCO for 60 epochs.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import License

from ..checkpoint_licensing import CheckpointLicensing
from ..checkpoint_origin import CheckpointOrigin
from ..training_dataset import TrainingDataset

LW_DETR_ORIGIN: CheckpointOrigin = CheckpointOrigin(
    authors="Qiang Chen et al., Baidu",
    project_url="https://github.com/Atten4Vis/LW-DETR",
    paper_url="https://arxiv.org/abs/2406.03459",
)

LW_DETR_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="AnnaZhang/lwdetr_tiny_60e_coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=LW_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="AnnaZhang/lwdetr_small_60e_coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=LW_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="AnnaZhang/lwdetr_medium_60e_coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=LW_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="AnnaZhang/lwdetr_large_60e_coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=LW_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="AnnaZhang/lwdetr_xlarge_60e_coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=LW_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="AnnaZhang/lwdetr_tiny_30e_objects365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365,),
        origin=LW_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="AnnaZhang/lwdetr_small_30e_objects365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365,),
        origin=LW_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="AnnaZhang/lwdetr_medium_30e_objects365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365,),
        origin=LW_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="AnnaZhang/lwdetr_large_30e_objects365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365,),
        origin=LW_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="AnnaZhang/lwdetr_xlarge_30e_objects365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365,),
        origin=LW_DETR_ORIGIN,
    ),
)
