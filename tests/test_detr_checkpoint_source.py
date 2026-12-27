import dataclasses
from pathlib import Path

import pytest
from conftest import CheckpointFactory
from file_downloader import DownloadError
from hugging_face_account import AccessToken, HubSettings, PretrainedKeywords, SnapshotNotCachedError
from license_kit import LicenseExpression
from model_downloader import DownloadedModel, ModelCatalog, ModelDownloader
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from object_detection import (
    DETECTION_WEIGHTS,
    DETECTOR_PRESETS,
    CustomClasses,
    DetectorBackend,
    DetectorSettings,
)
from object_detection.backends.detr import DetrFamily, DetrParameters
from object_detection.backends.detr.checkpoint import DetrCheckpointConfig, DetrCheckpointSource

TOKEN: AccessToken = AccessToken.parse("hf_test_token_not_real")
DETR: DetectorSettings = DETECTOR_PRESETS.load("detr/detr/resnet_50")


def parameters_of(settings: DetectorSettings) -> DetrParameters:
    assert isinstance(settings.backend_parameters, DetrParameters)
    return settings.backend_parameters


def downloader_with_token(cache: Path) -> ModelDownloader:
    return ModelDownloader(hub_settings=HubSettings(cache_directory=str(cache)).with_token(TOKEN))


def test_other_hub_repositories_take_the_settings_and_revision_of_every_call(tmp_path: Path) -> None:
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": DetrFamily.DETR.value, "revision": "0123abc"},
        weights="owner/model",
    )
    source: DetrCheckpointSource = DetrCheckpointSource.resolve(
        settings, parameters_of(settings), downloader_with_token(tmp_path)
    )
    assert source.location == "owner/model"
    assert source.keywords == PretrainedKeywords(
        pretrained_model_name_or_path="owner/model",
        revision="0123abc",
        token=TOKEN.secret,
        cache_dir=tmp_path,
        local_files_only=False,
    )
    assert source.use_assessment is None


def test_catalog_weights_load_from_their_verified_snapshot_folder(
    checkpoint_factory: CheckpointFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot: Path = checkpoint_factory(DetrFamily.DETR, "category_id_coco_placeholders")
    requests: list[tuple[ModelCatalog, str]] = []

    def resolve(
        downloader: ModelDownloader,
        catalog: ModelCatalog,
        name_or_path: str,
        *,
        licensing: LicenseExpression | None = None,
        companions: tuple[str, ...] = (),
    ) -> DownloadedModel:
        del downloader, licensing, companions
        requests.append((catalog, name_or_path))
        return DownloadedModel(
            path=snapshot / "model.safetensors",
            companion_paths=(snapshot / "config.json",),
            directory=snapshot,
            weights=catalog.get(name_or_path),
            assessment=None,
        )

    monkeypatch.setattr(ModelDownloader, "resolve", resolve)
    for weights in ("detr-resnet-50", "facebook/detr-resnet-50"):
        settings: DetectorSettings = dataclasses.replace(DETR, weights=weights)
        source: DetrCheckpointSource = DetrCheckpointSource.resolve(
            settings, parameters_of(settings), ModelDownloader()
        )
        assert source.location == str(snapshot)
        assert source.keywords["local_files_only"]
        assert DetrCheckpointConfig.read(source).family is DetrFamily.DETR
    assert requests == [(DETECTION_WEIGHTS, "detr-resnet-50"), (DETECTION_WEIGHTS, "facebook/detr-resnet-50")]


def test_offline_settings_fail_before_any_request_for_an_uncached_checkpoint(tmp_path: Path) -> None:
    offline: ModelDownloader = ModelDownloader(hub_settings=HubSettings(cache_directory=str(tmp_path), is_offline=True))
    with pytest.raises(SnapshotNotCachedError):
        DetectorSettings(
            backend=DetectorBackend.DETR, parameters={"family": DetrFamily.DETR.value}, weights="owner/model"
        ).build(offline)
    with pytest.raises(DownloadError, match="detr-resnet-50"):
        DETR.build(offline)


def test_local_directories_neither_touch_the_hub_nor_the_catalog_nor_resolve_a_token(
    checkpoint_factory: CheckpointFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: HubSettings) -> AccessToken | None:
        raise AssertionError("a local checkpoint must not resolve a token")

    monkeypatch.setattr(HubSettings, "token", refuse)
    directory: Path = checkpoint_factory(DetrFamily.DETR, "category_id_coco_placeholders")
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR, parameters={"family": DetrFamily.DETR.value}, weights=str(directory)
    )
    source: DetrCheckpointSource = DetrCheckpointSource.resolve(settings, parameters_of(settings), ModelDownloader())
    assert source.location == str(directory)
    assert source.keywords["local_files_only"]
    assert source.keywords["token"] is False
    assert isinstance(settings.build().label_set, CustomClasses)


def test_every_load_passes_the_keywords(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []

    def from_pretrained(**keywords: object) -> object:
        calls.append(keywords)
        return {}

    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", from_pretrained)
    monkeypatch.setattr(AutoModelForObjectDetection, "from_pretrained", from_pretrained)
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": DetrFamily.DETR.value, "revision": "v1"},
        weights="owner/model",
    )
    source: DetrCheckpointSource = DetrCheckpointSource.resolve(
        settings, parameters_of(settings), downloader_with_token(tmp_path)
    )
    source.load_processor()
    source.load_model()
    expected: dict[str, object] = {
        "pretrained_model_name_or_path": "owner/model",
        "revision": "v1",
        "token": TOKEN.secret,
        "cache_dir": tmp_path,
        "local_files_only": False,
    }
    assert calls == [expected, {**expected, "use_safetensors": True}]
