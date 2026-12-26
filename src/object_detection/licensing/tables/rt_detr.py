"""
RT-DETR checkpoints converted to ``transformers`` by ``PekingU``: COCO, and Objects365 pre-training followed by COCO for
``*_coco_o365``.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import License

from ..checkpoint_licensing import CheckpointLicensing
from ..checkpoint_origin import CheckpointOrigin
from ..training_dataset import TrainingDataset

RT_DETR_ORIGIN: CheckpointOrigin = CheckpointOrigin(
    authors="Yian Zhao et al., Baidu",
    project_url="https://github.com/lyuwenyu/RT-DETR",
    paper_url="https://arxiv.org/abs/2304.08069",
)

RT_DETR_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_r18vd",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=RT_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_r34vd",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=RT_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_r50vd",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=RT_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_r101vd",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=RT_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_r18vd_coco_o365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=RT_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_r50vd_coco_o365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=RT_DETR_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_r101vd_coco_o365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=RT_DETR_ORIGIN,
    ),
)
