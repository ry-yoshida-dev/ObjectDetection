"""
D-FINE checkpoints converted to ``transformers`` by ``ustc-community``. Datasets follow the D-FINE README: ``*-coco``
trained on COCO, ``*-obj365`` on Objects365, and ``*-obj2coco*`` pre-trained on Objects365 and fine-tuned on COCO.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata, checked 2026-12).
"""

from license_kit import License

from ..checkpoint_licensing import CheckpointLicensing
from ..checkpoint_origin import CheckpointOrigin
from ..training_dataset import TrainingDataset

D_FINE_ORIGIN: CheckpointOrigin = CheckpointOrigin(
    authors="Yansong Peng et al., University of Science and Technology of China",
    project_url="https://github.com/Peterande/D-FINE",
    paper_url="https://arxiv.org/abs/2410.13842",
)

D_FINE_CHECKPOINTS: tuple[CheckpointLicensing, ...] = (
    CheckpointLicensing(
        repository_id="ustc-community/dfine-nano-coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-small-coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-medium-coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-large-coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-xlarge-coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.COCO,),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-small-obj2coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-medium-obj2coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-xlarge-obj2coco",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-large-obj2coco-e25",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365, TrainingDataset.COCO),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-small-obj365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365,),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-medium-obj365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365,),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-large-obj365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365,),
        origin=D_FINE_ORIGIN,
    ),
    CheckpointLicensing(
        repository_id="ustc-community/dfine-xlarge-obj365",
        weights_license=License.APACHE_2_0.definition,
        training_datasets=(TrainingDataset.OBJECTS365,),
        origin=D_FINE_ORIGIN,
    ),
)
