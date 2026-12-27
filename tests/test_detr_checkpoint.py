from pathlib import Path
from typing import cast

import pytest
from conftest import CheckpointFactory
from file_downloader import DownloadError
from hugging_face_account import AccessToken, HubSettings, PretrainedKeywords, SnapshotNotCachedError
from inference_engine import Device, RuntimeSettings
from model_downloader import DownloadedModel, ModelDownloader, ModelWeights, WeightsSettings
from model_loader.transformers import TransformersLoader
from transformers import AutoModelForObjectDetection, PreTrainedModel

from object_detection import (
    DETECTION_WEIGHTS,
    DETECTOR_PRESETS,
    CustomClasses,
    DatasetClassSet,
    DetectorBackend,
    DetectorExporter,
    DetectorLoader,
    DetectorSettings,
    ObjectDetector,
)
from object_detection.backends.detr import DetrFamily

TOKEN: AccessToken = AccessToken.parse("hf_test_token_not_real")
DETR: DetectorSettings = DETECTOR_PRESETS.load("detr/detr/resnet_50")


def test_other_hub_repositories_load_with_the_hub_settings_and_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loaded: list[PretrainedKeywords] = []

    def load_configuration(loader: TransformersLoader) -> dict[str, object]:
        loaded.append(loader.keywords)
        raise FileNotFoundError(loader.location)

    monkeypatch.setattr(TransformersLoader, "load_configuration", load_configuration)
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": DetrFamily.DETR.value},
        weights=WeightsSettings(name="owner/model", revision="0123abc"),
    )
    downloader: ModelDownloader = ModelDownloader(
        hub_settings=HubSettings(cache_directory=str(tmp_path)).with_token(TOKEN)
    )
    with pytest.raises(FileNotFoundError, match="owner/model"):
        DetectorLoader.load(settings, downloader)
    with pytest.raises(FileNotFoundError, match="owner/model"):
        DetectorExporter().export(settings, tmp_path / "export", model_downloader=downloader)
    expected: PretrainedKeywords = PretrainedKeywords(
        pretrained_model_name_or_path="owner/model",
        revision="0123abc",
        token=TOKEN.secret,
        cache_dir=tmp_path,
        local_files_only=False,
    )
    assert loaded == [expected, expected]


@pytest.mark.parametrize("weights", ["detr-resnet-50", "facebook/detr-resnet-50"])
def test_catalog_weights_load_from_their_verified_snapshot_folder(
    checkpoint_factory: CheckpointFactory, monkeypatch: pytest.MonkeyPatch, weights: str
) -> None:
    snapshot: Path = checkpoint_factory(DetrFamily.DETR, "category_id_coco_placeholders")
    requests: list[ModelWeights] = []

    def download(downloader: ModelDownloader, weights: ModelWeights) -> DownloadedModel:
        del downloader
        requests.append(weights)
        return DownloadedModel(
            path=snapshot / "model.safetensors",
            companion_paths=(snapshot / "config.json",),
            directory=snapshot,
            weights=weights,
            license=weights.license,
        )

    monkeypatch.setattr(ModelDownloader, "download", download)
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": DetrFamily.DETR.value},
        weights=WeightsSettings(name=weights),
        dataset_class_set=DatasetClassSet.COCO80,
        execution=RuntimeSettings(device=Device.CPU),
    )
    detector: ObjectDetector = DetectorLoader.load(settings)
    assert detector.class_set is DatasetClassSet.COCO80.class_type
    declared: ModelWeights = DETECTION_WEIGHTS.get(weights)
    assert detector.license == declared.license
    assert requests == [declared]


def test_offline_settings_fail_before_any_request_for_an_uncached_checkpoint(tmp_path: Path) -> None:
    offline: ModelDownloader = ModelDownloader(hub_settings=HubSettings(cache_directory=str(tmp_path), is_offline=True))
    with pytest.raises(SnapshotNotCachedError):
        DetectorLoader.load(
            DetectorSettings(
                backend=DetectorBackend.DETR,
                parameters={"family": DetrFamily.DETR.value},
                weights=WeightsSettings(name="owner/model"),
            ),
            offline,
        )
    with pytest.raises(DownloadError, match="detr-resnet-50"):
        DetectorLoader.load(DETR, offline)


def test_local_directories_neither_touch_the_hub_nor_the_catalog_nor_resolve_a_token(
    checkpoint_factory: CheckpointFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse_token(self: HubSettings) -> AccessToken | None:
        raise AssertionError("a local checkpoint must not resolve a token")

    def refuse_download(self: ModelDownloader, *arguments: object, **options: object) -> DownloadedModel:
        raise AssertionError("a local checkpoint must not be downloaded")

    monkeypatch.setattr(HubSettings, "token", refuse_token)
    monkeypatch.setattr(ModelDownloader, "download", refuse_download)
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": DetrFamily.DETR.value},
        weights=WeightsSettings(name=str(checkpoint_factory(DetrFamily.DETR, "category_id_coco_placeholders"))),
        execution=RuntimeSettings(device=Device.CPU),
    )
    assert isinstance(DetectorLoader.load(settings).class_set, CustomClasses)


@pytest.mark.parametrize("family", DetrFamily)
def test_the_model_class_is_the_one_transformers_chooses(
    checkpoint_factory: CheckpointFactory, family: DetrFamily
) -> None:
    directory: Path = checkpoint_factory(family, "category_id_coco_placeholders")
    loader: TransformersLoader = TransformersLoader(HubSettings().pretrained_keywords(str(directory)))
    family.check_configuration(loader.load_configuration())
    chosen: PreTrainedModel = cast(PreTrainedModel, AutoModelForObjectDetection.from_pretrained(directory))
    assert type(chosen) is family.model_class
