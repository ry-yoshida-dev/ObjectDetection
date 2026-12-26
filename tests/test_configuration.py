import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
import yaml
from license_kit import License
from transformers import CONFIG_MAPPING

import object_detection
from object_detection import (
    DatasetLabelSet,
    DetectorBackend,
    DetectorSettings,
    OnnxRuntimeOptions,
    PostProcessing,
    PresetCatalog,
    RuntimeKind,
)

PRESET_DIRECTORY: Path = Path(object_detection.__file__).parent / "config"
PRESET_PATHS: list[Path] = sorted(PRESET_DIRECTORY.glob("*/*.yaml"))


def test_every_backend_has_presets_and_every_preset_directory_a_backend() -> None:
    assert {path.parent.name for path in PRESET_PATHS} == {backend.value for backend in DetectorBackend}
    for backend in DetectorBackend:
        assert PresetCatalog.names(backend)


@pytest.mark.parametrize("path", PRESET_PATHS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_every_preset_builds_valid_settings(path: Path) -> None:
    settings: DetectorSettings = PresetCatalog.load(DetectorBackend(path.parent.name), path.stem)
    assert settings.backend.value == path.parent.name
    assert settings.dataset_label_set is not None
    assert settings.runtime is RuntimeKind.PYTORCH
    assert settings.post_processing.class_names == ()
    assert settings.revision is None
    assert settings.weights_license is None
    assert settings.onnx_runtime == OnnxRuntimeOptions()
    section: object = yaml.safe_load(path.read_text(encoding="utf-8"))["detector"]
    assert isinstance(section, dict)
    assert set(cast("dict[str, object]", section)) == {
        "backend",
        "weights",
        "weights_license",
        "dataset_label_set",
        "batch_size",
        "device",
        "precision",
        "runtime",
        "onnx_runtime",
        "triton_url",
        "triton_protocol",
        "post_processing",
    }
    # Every ONNX Runtime option is written out at its default, so Hydra overrides of any of them need no "+".
    assert cast("dict[str, object]", section)["onnx_runtime"] == dataclasses.asdict(OnnxRuntimeOptions())


def test_objects365_presets_say_so() -> None:
    for backend, name in ((DetectorBackend.D_FINE, "large_obj365"), (DetectorBackend.LW_DETR, "tiny_objects365")):
        assert PresetCatalog.load(backend, name).dataset_label_set is DatasetLabelSet.OBJECTS365


def test_backend_model_types_are_known_to_transformers() -> None:
    for backend in DetectorBackend:
        assert backend.model_type in CONFIG_MAPPING
    assert DetectorBackend.DAB_DETR.model_type == "dab-detr"


def test_catalog_errors() -> None:
    with pytest.raises(KeyError, match="no preset"):
        PresetCatalog.load(DetectorBackend.D_FINE, "gigantic")
    with pytest.raises(FileNotFoundError):
        PresetCatalog.load_file(Path("missing.yaml"))
    with pytest.raises(KeyError, match="'detector' mapping"):
        PresetCatalog.parse("estimator: {}", "inline")
    with pytest.raises(TypeError, match="mapping"):
        PresetCatalog.parse("- a list", "inline")


def test_edited_preset_files_are_read(tmp_path: Path) -> None:
    document: str = (
        "detector:\n"
        + "  backend: detr\n"
        + "  weights: my/detr\n"
        + "  weights_license: Apache-2.0\n"
        + "  revision: 0123abc\n"
        + "  post_processing:\n"
        + "    confidence_threshold: 0.3\n"
        + "    class_names: [person, car]\n"
        + "    nms_iou_threshold: 0.6\n"
    )
    (tmp_path / "settings.yaml").write_text(document, encoding="utf-8")
    settings: DetectorSettings = PresetCatalog.load_file(tmp_path / "settings.yaml")
    assert settings.weights_license is License.APACHE_2_0
    assert settings.revision == "0123abc"
    assert settings.dataset_label_set is None
    assert settings.post_processing == PostProcessing(
        confidence_threshold=0.3, class_names=("person", "car"), nms_iou_threshold=0.6
    )


def test_unknown_preset_keys_are_rejected() -> None:
    with pytest.raises(ValueError, match="threshold"):
        PresetCatalog.parse("detector:\n  backend: detr\n  weights: a/b\n  threshold: 0.5\n", "inline")


@pytest.mark.parametrize(
    ("create", "message"),
    [
        (lambda: PostProcessing(confidence_threshold=1.5), "confidence_threshold"),
        (lambda: PostProcessing(confidence_threshold=float("nan")), "confidence_threshold"),
        (lambda: PostProcessing(max_detections=0), "max_detections"),
        (lambda: PostProcessing(class_names=("person", "person")), "repeat"),
        (lambda: PostProcessing(nms_iou_threshold=-0.1), "nms_iou_threshold"),
    ],
)
def test_post_processing_validation(create: Callable[[], PostProcessing], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        create()


def test_settings_validation() -> None:
    with pytest.raises(ValueError, match="weights"):
        DetectorSettings(backend=DetectorBackend.DETR, weights=" ")
    with pytest.raises(ValueError, match="batch_size"):
        DetectorSettings(backend=DetectorBackend.DETR, weights="a/b", batch_size=0)
    with pytest.raises(ValueError, match="revision"):
        DetectorSettings(backend=DetectorBackend.DETR, weights="a/b", revision=" ")
