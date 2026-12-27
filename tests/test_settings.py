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
    DETECTOR_PRESETS,
    DatasetLabelSet,
    DetectorBackend,
    DetectorSettings,
    OnnxRuntimeOptions,
    PostProcessing,
    RuntimeKind,
)
from object_detection.backends.detr import DetrFamily, DetrParameters

PRESET_DIRECTORY: Path = Path(object_detection.__file__).parent / "config"
PRESET_PATHS: list[Path] = sorted(PRESET_DIRECTORY.rglob("*.yaml"))


def preset_name(path: Path) -> str:
    return path.relative_to(PRESET_DIRECTORY).with_suffix("").as_posix()


def test_every_backend_and_family_has_presets_in_its_own_directory() -> None:
    directories: set[str] = {path.parent.relative_to(PRESET_DIRECTORY).as_posix() for path in PRESET_PATHS}
    families: set[str] = {f"{DetectorBackend.DETR}/{family}" for family in DetrFamily}
    assert directories == families | {
        backend.value for backend in DetectorBackend if backend is not DetectorBackend.DETR
    }
    assert list(DETECTOR_PRESETS.names()) == sorted(map(preset_name, PRESET_PATHS))


@pytest.mark.parametrize("path", PRESET_PATHS, ids=preset_name)
def test_every_preset_builds_valid_settings(path: Path) -> None:
    settings: DetectorSettings = DETECTOR_PRESETS.load(preset_name(path))
    assert settings.backend.value == path.relative_to(PRESET_DIRECTORY).parts[0]
    match settings.backend:
        case DetectorBackend.DETR:
            assert settings.backend_parameters == DetrParameters(family=DetrFamily(path.parent.name))
            assert settings.runtime is RuntimeKind.PYTORCH
        case DetectorBackend.RTMDET | DetectorBackend.ULTRALYTICS | DetectorBackend.YOLOX:
            assert settings.runtime is RuntimeKind.ONNX
            # Nearly every published ONNX file has a fixed batch of one image.
            assert settings.batch_size == 1
    assert settings.dataset_label_set is not None
    assert settings.post_processing.class_names == ()
    assert settings.weights_license is None
    assert settings.onnx_runtime == OnnxRuntimeOptions()
    section: object = yaml.safe_load(path.read_text(encoding="utf-8"))["detector"]
    assert isinstance(section, dict)
    # Every parameter is written out too, so Hydra overrides of any of them need no "+".
    written: object = cast("dict[str, object]", section)["parameters"]
    assert isinstance(written, dict)
    assert set(cast("dict[str, object]", written)) == set(vars(settings.backend_parameters))
    assert set(cast("dict[str, object]", section)) == {
        "backend",
        "parameters",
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
    for name in ("detr/d_fine/large_obj365", "detr/lw_detr/tiny_objects365"):
        assert DETECTOR_PRESETS.load(name).dataset_label_set is DatasetLabelSet.OBJECTS365


def test_family_model_types_are_known_to_transformers() -> None:
    for family in DetrFamily:
        assert family.model_type in CONFIG_MAPPING
    assert DetrFamily.DAB_DETR.model_type == "dab-detr"


def test_preset_errors(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="no preset"):
        DETECTOR_PRESETS.load("detr/d_fine/gigantic")
    with pytest.raises(FileNotFoundError):
        DETECTOR_PRESETS.load_file(Path("missing.yaml"))
    settings_path: Path = tmp_path / "settings.yaml"
    settings_path.write_text("estimator: {}", encoding="utf-8")
    with pytest.raises(KeyError, match="detector"):
        DETECTOR_PRESETS.load_file(settings_path)
    settings_path.write_text("- a list", encoding="utf-8")
    with pytest.raises(TypeError, match="mapping"):
        DETECTOR_PRESETS.load_file(settings_path)


def test_edited_preset_files_are_read(tmp_path: Path) -> None:
    document: str = (
        "detector:\n"
        + "  backend: detr\n"
        + "  parameters:\n"
        + "    family: detr\n"
        + "    revision: 0123abc\n"
        + "  weights: my/detr\n"
        + "  weights_license: Apache-2.0\n"
        + "  post_processing:\n"
        + "    confidence_threshold: 0.3\n"
        + "    class_names: [person, car]\n"
    )
    (tmp_path / "settings.yaml").write_text(document, encoding="utf-8")
    settings: DetectorSettings = DETECTOR_PRESETS.load_file(tmp_path / "settings.yaml")
    assert settings.weights_license is License.APACHE_2_0
    assert settings.backend_parameters == DetrParameters(family=DetrFamily.DETR, revision="0123abc")
    assert settings.dataset_label_set is None
    assert settings.post_processing == PostProcessing(confidence_threshold=0.3, class_names=("person", "car"))


def test_unknown_preset_keys_are_rejected(tmp_path: Path) -> None:
    settings_path: Path = tmp_path / "settings.yaml"
    settings_path.write_text(
        "detector:\n  backend: detr\n  parameters: {family: detr}\n  weights: a/b\n  threshold: 0.5\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="threshold"):
        DETECTOR_PRESETS.load_file(settings_path)


@pytest.mark.parametrize(
    ("create", "message"),
    [
        (lambda: PostProcessing(confidence_threshold=1.5), "confidence_threshold"),
        (lambda: PostProcessing(confidence_threshold=float("nan")), "confidence_threshold"),
        (lambda: PostProcessing(max_detections=0), "max_detections"),
        (lambda: PostProcessing(class_names=("person", "person")), "repeat"),
    ],
)
def test_post_processing_validation(create: Callable[[], PostProcessing], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        create()


def test_settings_validation() -> None:
    with pytest.raises(ValueError, match="weights"):
        DetectorSettings(backend=DetectorBackend.DETR, parameters={"family": DetrFamily.DETR.value}, weights=" ")
    with pytest.raises(ValueError, match="batch_size"):
        DetectorSettings(
            backend=DetectorBackend.DETR, parameters={"family": DetrFamily.DETR.value}, weights="a/b", batch_size=0
        )
    with pytest.raises(ValueError, match="revision"):
        DetectorSettings(
            backend=DetectorBackend.DETR, parameters={"family": DetrFamily.DETR.value, "revision": " "}, weights="a/b"
        )


def test_parameters_are_checked_by_the_method() -> None:
    def settings(parameters: dict[str, object | None]) -> DetectorSettings:
        return DetectorSettings(backend=DetectorBackend.DETR, parameters=parameters, weights="a/b")

    with pytest.raises(ValueError, match="family"):
        settings({})
    with pytest.raises(ValueError, match="score_threshold"):
        settings({"family": "detr", "score_threshold": 0.5})
    with pytest.raises(ValueError, match="revision"):
        settings({"family": "detr", "revision": 7})
    with pytest.raises(ValueError):
        settings({"family": "yolox"})


def test_settings_are_equal_when_their_parameters_build_the_same() -> None:
    written_out: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR, parameters={"family": "detr", "revision": None}, weights="a/b"
    )
    short: DetectorSettings = dataclasses.replace(written_out, parameters={"family": "detr"})
    assert short == written_out
    assert short != dataclasses.replace(written_out, parameters={"family": "yolos"})
