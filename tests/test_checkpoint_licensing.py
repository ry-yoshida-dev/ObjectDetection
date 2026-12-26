import dataclasses
from pathlib import Path

import pytest
from conftest import CheckpointFactory
from license_kit import (
    IntendedUse,
    License,
    Obligation,
    Permission,
    UseAssessment,
    UsePolicy,
    UseRestrictionError,
)

import object_detection
from object_detection import (
    UNDECLARED_LICENSE,
    CheckpointCatalog,
    CheckpointLicensing,
    CheckpointOrigin,
    DatasetLabelSet,
    DetectorBackend,
    DetectorSettings,
    Device,
    ObjectDetector,
    PostProcessing,
    PresetCatalog,
    RuntimeKind,
    TrainingDataset,
)
from object_detection.exports import DetectorExportManifest

PRESET_PATHS: list[Path] = sorted((Path(object_detection.__file__).parent / "config").glob("*/*.yaml"))
RESEARCH: IntendedUse = IntendedUse(
    is_commercial=False,
    is_research_only=True,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=False,
    is_redistributed=False,
    is_offered_over_network=False,
)
COMMERCIAL_PRODUCT: IntendedUse = dataclasses.replace(
    RESEARCH, is_commercial=True, is_research_only=False, is_redistributed=True
)
DETR: DetectorSettings = PresetCatalog.load(DetectorBackend.DETR, "resnet_50")


@pytest.mark.parametrize("path", PRESET_PATHS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_every_preset_declares_its_licensing_and_origin(path: Path) -> None:
    backend: DetectorBackend = DetectorBackend(path.parent.name)
    settings: DetectorSettings = PresetCatalog.load(backend, path.stem)
    licensing: CheckpointLicensing = PresetCatalog.licensing(backend, path.stem)
    assert licensing.repository_id == settings.weights_path
    assert settings.declared_licensing() == licensing
    assert licensing.weights_license == License.APACHE_2_0.definition
    assert licensing.hub_url == f"https://huggingface.co/{settings.weights_path}"
    origin: CheckpointOrigin = licensing.origin
    assert origin.authors.strip()
    assert origin.project_url.startswith("https://")
    assert origin.paper_url is not None and origin.paper_url.startswith("https://arxiv.org/abs/")
    label_dataset: TrainingDataset = (
        TrainingDataset.OBJECTS365 if settings.dataset_label_set is DatasetLabelSet.OBJECTS365 else TrainingDataset.COCO
    )
    assert label_dataset in licensing.training_datasets


def test_every_declared_checkpoint_has_a_preset() -> None:
    preset_weights: set[str] = {
        PresetCatalog.load(DetectorBackend(path.parent.name), path.stem).weights_path for path in PRESET_PATHS
    }
    assert {entry.repository_id for entry in CheckpointCatalog.entries()} == preset_weights
    assert CheckpointCatalog.licensing_of("someone/unknown") is None


def test_research_use_is_permitted_with_its_requirements() -> None:
    assessment: UseAssessment = DETR.check_use(UsePolicy(intended_use=RESEARCH))
    assert assessment.permission is Permission.ALLOWED
    assert assessment.requirements == frozenset()


def test_commercial_use_is_unspecified_by_the_training_data_terms() -> None:
    with pytest.raises(UseRestrictionError) as raised:
        DETR.check_use(UsePolicy(intended_use=COMMERCIAL_PRODUCT))
    assert raised.value.work_name == "facebook/detr-resnet-50"
    restricting: set[str] = {restriction.license.short_title for restriction in raised.value.assessment.restrictions}
    assert restricting == {"COCO terms"}
    accepting: UsePolicy = UsePolicy(
        intended_use=COMMERCIAL_PRODUCT,
        accepted_permissions=frozenset({Permission.ALLOWED, Permission.UNSPECIFIED}),
    )
    assessment: UseAssessment = DETR.check_use(accepting)
    attributed: set[str] = {
        requirement.license.short_title
        for requirement in assessment.requirements
        if requirement.obligation is Obligation.ATTRIBUTION
    }
    assert attributed == {"Apache 2.0", "COCO terms"}


def test_objects365_terms_leave_non_research_use_unspecified() -> None:
    settings: DetectorSettings = PresetCatalog.load(DetectorBackend.D_FINE, "small_obj365")
    personal: IntendedUse = dataclasses.replace(RESEARCH, is_research_only=False)
    with pytest.raises(UseRestrictionError):
        settings.check_use(UsePolicy(intended_use=personal))
    assert DETR.check_use(UsePolicy(intended_use=personal)).permission is Permission.ALLOWED


def test_undeclared_checkpoints_are_refused_unless_described(tmp_path: Path) -> None:
    settings: DetectorSettings = DetectorSettings(backend=DetectorBackend.DETR, weights_path=str(tmp_path))
    assert settings.declared_licensing() is None
    # Private research involves no kind of use a license could restrict, so it is assessed as allowed even here.
    assert settings.check_use(UsePolicy(intended_use=RESEARCH)).permission is Permission.ALLOWED
    with pytest.raises(UseRestrictionError) as raised:
        settings.check_use(UsePolicy(intended_use=dataclasses.replace(RESEARCH, is_research_only=False)))
    assert raised.value.assessment.licenses == frozenset({UNDECLARED_LICENSE})
    own: CheckpointLicensing = CheckpointLicensing(
        repository_id="me/helmets",
        weights_license=License.MIT.definition,
        training_datasets=(),
        origin=CheckpointOrigin(authors="Me", project_url="https://example.com", paper_url=None),
    )
    assert settings.check_use(UsePolicy(intended_use=COMMERCIAL_PRODUCT), own).permission is Permission.ALLOWED


def test_the_policy_is_checked_before_anything_is_loaded() -> None:
    settings: DetectorSettings = dataclasses.replace(DETR, weights_path="nobody/missing-checkpoint")
    for checked in (settings, DETR):
        with pytest.raises(UseRestrictionError):
            checked.build(use_policy=UsePolicy(intended_use=COMMERCIAL_PRODUCT))


def test_built_detectors_carry_the_assessment(checkpoint_factory: CheckpointFactory) -> None:
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        weights_path=str(checkpoint_factory(DetectorBackend.DETR, "category_id_coco_placeholders")),
        dataset_label_set=DatasetLabelSet.COCO,
        device=Device.CPU,
        post_processing=PostProcessing(),
    )
    licensing: CheckpointLicensing = PresetCatalog.licensing(DetectorBackend.DETR, "resnet_50")
    detector: ObjectDetector = settings.build(use_policy=UsePolicy(intended_use=RESEARCH), licensing=licensing)
    assert detector.use_assessment is not None
    assert detector.use_assessment.permission is Permission.ALLOWED
    assert settings.build().use_assessment is None


def test_export_directories_are_looked_up_by_their_source(tmp_path: Path) -> None:
    DetectorExportManifest(
        backend=DetectorBackend.DETR,
        source_weights_path="facebook/detr-resnet-50",
        runtime=RuntimeKind.ONNX,
        detector="detector.onnx",
    ).write(tmp_path)
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR, weights_path=str(tmp_path), runtime=RuntimeKind.ONNX
    )
    licensing: CheckpointLicensing | None = settings.declared_licensing()
    assert licensing is not None and licensing.repository_id == "facebook/detr-resnet-50"


def test_licensing_is_validated() -> None:
    origin: CheckpointOrigin = CheckpointOrigin(authors="A", project_url="https://example.com", paper_url=None)
    with pytest.raises(ValueError, match="owner"):
        CheckpointLicensing(
            repository_id="no-owner", weights_license=License.MIT.definition, training_datasets=(), origin=origin
        )
    with pytest.raises(ValueError, match="repeat"):
        CheckpointLicensing(
            repository_id="a/b",
            weights_license=License.MIT.definition,
            training_datasets=(TrainingDataset.COCO, TrainingDataset.COCO),
            origin=origin,
        )
    with pytest.raises(ValueError, match="authors"):
        CheckpointOrigin(authors=" ", project_url="https://example.com", paper_url=None)
    with pytest.raises(ValueError, match="URL"):
        CheckpointOrigin(authors="A", project_url="example.com", paper_url=None)
