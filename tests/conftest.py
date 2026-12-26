import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from huggingface_hub import constants
from huggingface_hub.utils import _auth  # pyright: ignore[reportPrivateUsage]
from tiny_checkpoints import save_checkpoint

from object_detection import DetectorBackend

ID2LABEL_DIRECTORY: Path = Path(__file__).parent / "data" / "id2label"
CONTIGUOUS_COCO_BACKENDS: frozenset[DetectorBackend] = frozenset(
    {DetectorBackend.D_FINE, DetectorBackend.RT_DETR, DetectorBackend.RT_DETR_V2}
)

TOKEN_VARIABLES: tuple[str, ...] = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_OIDC_RESOURCE", "HF_OIDC_ID_TOKEN")

type CheckpointFactory = Callable[[DetectorBackend, str], Path]


@pytest.fixture(autouse=True)
def isolated_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the stored login to a temporary folder and hide tokens of the environment, so no real token is read."""
    login_directory: Path = tmp_path / "login"
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(login_directory / "token"))
    monkeypatch.setattr(constants, "HF_STORED_TOKENS_PATH", str(login_directory / "stored_tokens"))
    monkeypatch.setattr(_auth, "_OAUTH_REFRESH_CACHE", None)
    for name in TOKEN_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return login_directory


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-pretrained", action="store_true", help="run tests downloading real model weights (marker pretrained)"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-pretrained"):
        return
    skip_pretrained: pytest.MarkDecorator = pytest.mark.skip(reason="needs --run-pretrained")
    for item in items:
        if "pretrained" in item.keywords:
            item.add_marker(skip_pretrained)


def load_id2label(name: str) -> dict[int, str]:
    """
    Read the ``id2label`` of real checkpoints saved under ``data/id2label``.
    """
    document: object = json.loads((ID2LABEL_DIRECTORY / f"{name}.json").read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    id2label: object = cast("dict[str, object]", document)["id2label"]
    assert isinstance(id2label, dict)
    return {int(key): str(label) for key, label in cast("dict[str, object]", id2label).items()}


def coco_labels_of(backend: DetectorBackend) -> str:
    """
    Return the COCO ``id2label`` variant the real checkpoints of a backend use.
    """
    if backend in CONTIGUOUS_COCO_BACKENDS:
        return "contiguous_coco_darknet_names"
    return "category_id_coco_placeholders"


@pytest.fixture(scope="session")
def checkpoint_factory(tmp_path_factory: pytest.TempPathFactory) -> CheckpointFactory:
    """
    Tiny random checkpoints by backend and ``id2label`` variant, each saved once per session.
    """
    directories: dict[tuple[DetectorBackend, str], Path] = {}

    def factory(backend: DetectorBackend, labels: str) -> Path:
        key: tuple[DetectorBackend, str] = (backend, labels)
        if key not in directories:
            directory: Path = tmp_path_factory.mktemp(f"{backend.value}_{labels}")
            directories[key] = save_checkpoint(backend, load_id2label(labels), directory)
        return directories[key]

    return factory
