import dataclasses
import re
from pathlib import Path

import pytest
from conftest import CheckpointFactory
from file_downloader import RemoteFile
from license_kit import (
    UNDECLARED_LICENSE,
    DatasetTerms,
    IntendedUse,
    License,
    Obligation,
    Permission,
    UseAssessment,
    UsePolicy,
    UseRestrictionError,
)
from model_downloader import HubSnapshot, ModelDownloader, ModelWeights, SnapshotFile, UnknownModelError, WeightFormat

from object_detection import (
    DETECTION_WEIGHTS,
    DETECTOR_PRESETS,
    DatasetLabelSet,
    DetectorBackend,
    DetectorSettings,
    Device,
    ObjectDetector,
    PostProcessing,
    RuntimeKind,
)
from object_detection.backends.detr import DetrFamily
from object_detection.backends.detr.export import DetrExportManifest
from object_detection.backends.detr.weights import DetrWeightsPublisher
from object_detection.backends.detr.weights.checkpoint_file import DetrCheckpointFile

COMMIT: re.Pattern[str] = re.compile(r"[0-9a-f]{40}")
SHA256: re.Pattern[str] = re.compile(r"[0-9a-f]{64}")
LOADED_FILES: tuple[str, ...] = ("model.safetensors", "config.json", "preprocessor_config.json")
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
DETR: DetectorSettings = DETECTOR_PRESETS.load("detr/detr/resnet_50")


def checking(intended_use: IntendedUse, *, is_unspecified_accepted: bool = False) -> ModelDownloader:
    return ModelDownloader(
        use_policy=UsePolicy(intended_use=intended_use, is_unspecified_accepted=is_unspecified_accepted)
    )


@pytest.mark.parametrize("name", DETECTOR_PRESETS.names())
def test_every_preset_names_declared_catalog_weights(name: str) -> None:
    settings: DetectorSettings = DETECTOR_PRESETS.load(name)
    weights: ModelWeights = DETECTION_WEIGHTS.get(settings.weights)
    assert weights.name == settings.weights
    assert weights.weights_license == (
        License.AGPL_3_0_ONLY if settings.backend is DetectorBackend.ULTRALYTICS else License.APACHE_2_0
    )
    assert weights.origin.authors.strip()
    assert weights.origin.project_url.startswith("https://")
    # Ultralytics publishes no paper of its models.
    if settings.backend is not DetectorBackend.ULTRALYTICS:
        assert weights.origin.paper_url is not None and weights.origin.paper_url.startswith("https://arxiv.org/abs/")
    label_dataset: DatasetTerms = (
        DatasetTerms.OBJECTS365 if settings.dataset_label_set is DatasetLabelSet.OBJECTS365 else DatasetTerms.COCO
    )
    assert label_dataset in weights.training_datasets


@pytest.mark.parametrize("name", [name for name in DETECTOR_PRESETS.names() if name.startswith("detr/")])
def test_hub_checkpoints_are_pinned(name: str) -> None:
    weights: ModelWeights = DETECTION_WEIGHTS.get(DETECTOR_PRESETS.load(name).weights)
    snapshot: HubSnapshot | None = weights.snapshot
    assert snapshot is not None
    assert weights.name == snapshot.repository_id.split("/")[1]
    assert DETECTION_WEIGHTS.get(snapshot.repository_id) == weights
    assert COMMIT.fullmatch(snapshot.revision)
    assert tuple(snapshot_file.path for snapshot_file in snapshot.files) == LOADED_FILES
    assert all(snapshot_file.size_bytes is not None for snapshot_file in snapshot.files)
    assert weights.weight_format is WeightFormat.SAFETENSORS


@pytest.mark.parametrize("name", [name for name in DETECTOR_PRESETS.names() if not name.startswith("detr/")])
def test_published_onnx_files_are_pinned(name: str) -> None:
    weights: ModelWeights = DETECTION_WEIGHTS.get(DETECTOR_PRESETS.load(name).weights)
    assert weights.weight_format is WeightFormat.ONNX
    file: RemoteFile = weights.file
    assert file.filename.endswith((".onnx", ".zip"))
    assert file.sha256 is not None and SHA256.fullmatch(file.sha256)
    assert file.size_bytes is not None


def test_every_catalog_checkpoint_has_a_preset() -> None:
    preset_weights: set[str] = {DETECTOR_PRESETS.load(name).weights for name in DETECTOR_PRESETS.names()}
    assert set(DETECTION_WEIGHTS.names) == preset_weights
    with pytest.raises(UnknownModelError):
        DETECTION_WEIGHTS.get("someone/unknown")


def test_research_use_is_permitted_with_its_requirements() -> None:
    assessment: UseAssessment | None = checking(RESEARCH).assess(DETECTION_WEIGHTS, DETR.weights)
    assert assessment is not None
    assert assessment.permission is Permission.ALLOWED
    assert assessment.requirements == frozenset()


def test_commercial_use_is_unspecified_by_the_training_data_terms() -> None:
    with pytest.raises(UseRestrictionError) as raised:
        checking(COMMERCIAL_PRODUCT).assess(DETECTION_WEIGHTS, DETR.weights)
    assert raised.value.work_name == "detr-resnet-50"
    restricting: set[str] = {restriction.license.short_title for restriction in raised.value.assessment.restrictions}
    assert restricting == {"COCO terms", "ImageNet-1K terms"}
    assessment: UseAssessment | None = checking(COMMERCIAL_PRODUCT, is_unspecified_accepted=True).assess(
        DETECTION_WEIGHTS, DETR.weights
    )
    assert assessment is not None
    attributed: set[str] = {
        requirement.license.short_title
        for requirement in assessment.requirements
        if requirement.obligation is Obligation.ATTRIBUTION
    }
    assert attributed == {"Apache 2.0", "COCO terms"}


BACKBONE_DATASETS: dict[str, tuple[DatasetTerms, ...]] = {
    "detr-resnet-50": (DatasetTerms.IMAGENET_1K,),
    "deformable-detr": (DatasetTerms.IMAGENET_1K,),
    "conditional-detr-resnet-50": (DatasetTerms.IMAGENET_1K,),
    "dab-detr-resnet-50": (DatasetTerms.IMAGENET_1K,),
    "yolos-tiny": (DatasetTerms.IMAGENET_1K,),
    "rtdetr_r18vd": (DatasetTerms.IMAGENET_1K,),
    "rtdetr_v2_r34vd": (DatasetTerms.IMAGENET_1K,),
    "rtdetr_r50vd_coco_o365": (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K),
    "rtdetr_v2_r101vd": (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K),
    "dfine-nano-coco": (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K),
    "rf-detr-base": (DatasetTerms.IMAGENET_21K,),
    "lwdetr_tiny_60e_coco": (),
}
IMAGENET: frozenset[DatasetTerms] = frozenset({DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K})


@pytest.mark.parametrize(("name", "backbone_datasets"), BACKBONE_DATASETS.items())
def test_backbone_pre_training_is_declared_where_cited(name: str, backbone_datasets: tuple[DatasetTerms, ...]) -> None:
    weights: ModelWeights = DETECTION_WEIGHTS.get(name)
    assert tuple(dataset for dataset in weights.training_datasets if dataset in IMAGENET) == backbone_datasets


def test_redistribution_of_imagenet_trained_weights_is_unspecified() -> None:
    redistribution: IntendedUse = dataclasses.replace(RESEARCH, is_redistributed=True)
    for name in ("detr-resnet-50", "rf-detr-base"):
        with pytest.raises(UseRestrictionError) as raised:
            checking(redistribution).assess(DETECTION_WEIGHTS, name)
        assert raised.value.assessment.permission is Permission.UNSPECIFIED
    assessment: UseAssessment | None = checking(redistribution).assess(DETECTION_WEIGHTS, "lwdetr_tiny_60e_coco")
    assert assessment is not None and assessment.permission is not Permission.UNSPECIFIED


def test_dataset_terms_leave_non_research_use_unspecified() -> None:
    personal: IntendedUse = dataclasses.replace(RESEARCH, is_research_only=False)
    expected: dict[str, set[str]] = {
        "lwdetr_tiny_30e_objects365": {"Objects365 terms"},
        "dfine-small-obj365": {"Objects365 terms", "ImageNet-1K terms", "ImageNet-21K terms"},
        "detr-resnet-50": {"ImageNet-1K terms"},
    }
    for name, restricting in expected.items():
        with pytest.raises(UseRestrictionError) as raised:
            checking(personal).assess(DETECTION_WEIGHTS, name)
        assert {restriction.license.short_title for restriction in raised.value.assessment.restrictions} == restricting


def test_local_checkpoints_are_undeclared_unless_their_license_is_given(checkpoint_factory: CheckpointFactory) -> None:
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": DetrFamily.DETR.value},
        weights=str(checkpoint_factory(DetrFamily.DETR, "category_id_coco_placeholders")),
        dataset_label_set=DatasetLabelSet.COCO80,
        device=Device.CPU,
        post_processing=PostProcessing(),
    )
    # Private research involves no kind of use a license could restrict, so it is assessed as allowed even here.
    research: ObjectDetector = settings.build(checking(RESEARCH))
    assert research.use_assessment is not None and research.use_assessment.permission is Permission.ALLOWED
    with pytest.raises(UseRestrictionError) as raised:
        settings.build(checking(COMMERCIAL_PRODUCT))
    assert raised.value.assessment.licenses == frozenset({UNDECLARED_LICENSE})
    own: DetectorSettings = dataclasses.replace(settings, weights_license=License.MIT)
    detector: ObjectDetector = own.build(checking(COMMERCIAL_PRODUCT))
    assert detector.use_assessment is not None and detector.use_assessment.permission is Permission.ALLOWED
    assert own.build().use_assessment is None


def test_the_policy_is_checked_before_anything_is_loaded() -> None:
    other: DetectorSettings = dataclasses.replace(DETR, weights="nobody/missing-checkpoint")
    for checked in (other, DETR):
        with pytest.raises(UseRestrictionError):
            checked.build(checking(COMMERCIAL_PRODUCT))


@pytest.mark.parametrize("source", ["detr-resnet-50", "facebook/detr-resnet-50"])
def test_export_directories_are_assessed_by_their_source(tmp_path: Path, source: str) -> None:
    DetrExportManifest(
        family=DetrFamily.DETR, source_weights=source, runtime=RuntimeKind.ONNX, detector="detector.onnx"
    ).write(tmp_path)
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": DetrFamily.DETR.value},
        weights=str(tmp_path),
        runtime=RuntimeKind.ONNX,
    )
    with pytest.raises(UseRestrictionError) as raised:
        settings.build(checking(COMMERCIAL_PRODUCT))
    assert {restriction.license.short_title for restriction in raised.value.assessment.restrictions} == {
        "COCO terms",
        "ImageNet-1K terms",
    }
    with pytest.raises(ValueError, match="catalog weights"):
        dataclasses.replace(settings, weights_license=License.MIT).build(checking(COMMERCIAL_PRODUCT))


def test_catalog_weights_take_neither_a_license_nor_a_revision() -> None:
    for weights in ("detr-resnet-50", "facebook/detr-resnet-50"):
        with pytest.raises(ValueError, match="catalog weights"):
            DetectorSettings(
                backend=DetectorBackend.DETR,
                parameters={"family": DetrFamily.DETR.value},
                weights=weights,
                weights_license=License.MIT,
            )
        with pytest.raises(ValueError, match="catalog weights"):
            DetectorSettings(
                backend=DetectorBackend.DETR,
                parameters={"family": DetrFamily.DETR.value, "revision": "main"},
                weights=weights,
            )


def test_checkpoint_families_declare_the_files_from_pretrained_reads() -> None:
    family: DetrWeightsPublisher = DetrWeightsPublisher(
        owner="me", origin=DETECTION_WEIGHTS.get("detr-resnet-50").origin, weights_license=License.MIT
    )
    digest: str = "0" * 64
    weights_file, config_file, processor_file = (SnapshotFile(path=path, sha256=digest) for path in DetrCheckpointFile)
    weights: ModelWeights = family.weights(
        "helmets", "main", weights_file, config_file, processor_file, (DatasetTerms.COCO,)
    )
    assert weights.name == "helmets"
    assert weights.snapshot is not None and weights.snapshot.repository_id == "me/helmets"
    assert weights.weights_license == License.MIT
    with pytest.raises(ValueError, match="files of me/helmets"):
        family.weights("helmets", "main", config_file, weights_file, processor_file, ())
    with pytest.raises(ValueError):
        DetrWeightsPublisher(owner="not/an/owner", origin=weights.origin, weights_license=License.MIT)
