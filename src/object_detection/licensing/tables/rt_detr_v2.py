"""
RT-DETRv2 checkpoints converted to ``transformers`` by ``PekingU``, trained on COCO.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import DatasetTerms, License, WorkOrigin

from ..checkpoint_licensing import CheckpointLicensing

RT_DETR_V2_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Wenyu Lv et al., Baidu",
    project_url="https://github.com/lyuwenyu/RT-DETR",
    paper_url="https://arxiv.org/abs/2407.17140",
)

RT_DETR_V2_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_v2_r18vd",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=RT_DETR_V2_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_v2_r34vd",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=RT_DETR_V2_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_v2_r50vd",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=RT_DETR_V2_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="PekingU/rtdetr_v2_r101vd",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(DatasetTerms.COCO,),
        origin=RT_DETR_V2_ORIGIN,
    ),
)
