import dataclasses
from pathlib import Path

import pytest
from conftest import CheckpointFactory
from hugging_face_account import (
    AccessToken,
    GivenCredential,
    HubSettings,
    PretrainedKeywords,
    SnapshotNotCachedError,
)
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from object_detection import DetectorBackend, DetectorSettings, PresetCatalog
from object_detection.backends.detr import CheckpointConfig, CheckpointSource

TOKEN: AccessToken = AccessToken.parse("hf_test_token_not_real")


def test_hub_checkpoints_take_the_settings_of_every_call(tmp_path: Path) -> None:
    settings: HubSettings = HubSettings(credential=GivenCredential(TOKEN), cache_directory=tmp_path)
    source: CheckpointSource = CheckpointSource.of("owner/model", "0123abc", settings)
    assert source.location == "owner/model"
    assert source.revision == "0123abc"
    assert source.keywords == PretrainedKeywords(token=TOKEN.secret, cache_dir=tmp_path, local_files_only=False)


def test_offline_settings_fail_before_any_request_for_an_uncached_checkpoint(tmp_path: Path) -> None:
    settings: HubSettings = HubSettings(cache_directory=tmp_path, is_offline=True)
    with pytest.raises(SnapshotNotCachedError):
        CheckpointSource.of("owner/model", None, settings)
    with pytest.raises(SnapshotNotCachedError):
        PresetCatalog.load(DetectorBackend.DETR, "resnet_50").build(hub_settings=settings)


def test_local_directories_neither_touch_the_hub_nor_resolve_a_token(
    checkpoint_factory: CheckpointFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: HubSettings) -> AccessToken | None:
        raise AssertionError("a local checkpoint must not resolve a token")

    monkeypatch.setattr(HubSettings, "token", refuse)
    directory: Path = checkpoint_factory(DetectorBackend.DETR, "category_id_coco_placeholders")
    source: CheckpointSource = CheckpointSource.of(str(directory), "ignored", HubSettings())
    assert source == CheckpointSource.local(directory)
    assert source.keywords["local_files_only"]
    assert CheckpointConfig.read(source).model_type == "detr"
    settings: DetectorSettings = DetectorSettings(backend=DetectorBackend.DETR, weights_path=str(directory))
    assert settings.build(hub_settings=HubSettings()).label_set.name == str(directory)


def test_every_load_passes_the_revision_and_keywords(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    def record(name: str) -> object:
        def from_pretrained(location: str, **keywords: object) -> object:
            calls.append((location, keywords))
            return {}

        return from_pretrained

    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", record("processor"))
    monkeypatch.setattr(AutoModelForObjectDetection, "from_pretrained", record("model"))
    source: CheckpointSource = CheckpointSource.of(
        "owner/model", "v1", HubSettings(credential=GivenCredential(TOKEN), cache_directory=tmp_path)
    )
    source.load_processor()
    source.load_model()
    expected: dict[str, object] = {
        "revision": "v1",
        "token": TOKEN.secret,
        "cache_dir": tmp_path,
        "local_files_only": False,
    }
    assert calls[0] == ("owner/model", expected)
    assert calls[1] == ("owner/model", {**expected, "use_safetensors": True})


def test_settings_pass_their_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    sources: list[CheckpointSource] = []

    def read(source: CheckpointSource) -> CheckpointConfig:
        sources.append(source)
        raise OSError("stop before loading")

    monkeypatch.setattr(CheckpointConfig, "read", read)
    settings: DetectorSettings = dataclasses.replace(
        PresetCatalog.load(DetectorBackend.DETR, "resnet_50"), revision="1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b"
    )
    with pytest.raises(OSError, match="stop"):
        settings.build(hub_settings=HubSettings(credential=GivenCredential(TOKEN)))
    assert sources[0].revision == "1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b"
    assert sources[0].keywords["token"] == TOKEN.secret
