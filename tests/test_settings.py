import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
import yaml
from dataclass_initializer import DataclassInitializer
from inference_engine import OnnxRuntimeOptions, RuntimeKind, RuntimeSettings
from license_kit import License
from model_downloader import WeightsSettings

import object_detection
from object_detection import (
    DETECTOR_PRESETS,
    DatasetClassSet,
    DetectorBackend,
    DetectorLoader,
    DetectorSettings,
    PostProcessing,
)
from object_detection.backends.detr import DetrFamily
from object_detection.backends.detr.parameters import DetrParameters
from object_detection.backends.onnx_file.parameters import OnnxParameters
from object_detection.backends.onnx_file.yolox.parameters import YoloxParameters
from object_detection.backends.ultralytics.parameters import UltralyticsParameters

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
            parameters: object = DataclassInitializer.build(DetrParameters, settings.parameters)
            assert parameters == DetrParameters(family=DetrFamily(path.parent.name))
            assert settings.execution.runtime is RuntimeKind.PYTORCH
        case DetectorBackend.RTMDET:
            parameters = OnnxParameters.from_settings(settings)
        case DetectorBackend.ULTRALYTICS:
            parameters = UltralyticsParameters.from_settings(settings)
        case DetectorBackend.YOLOX:
            parameters = YoloxParameters.from_settings(settings)
    if settings.backend is not DetectorBackend.DETR:
        assert settings.execution.runtime is RuntimeKind.ONNX
        # Nearly every published ONNX file has a fixed batch of one image.
        assert settings.execution.batch_size == 1
    assert settings.dataset_class_set is not None
    assert settings.post_processing.class_names == ()
    assert settings.weights == WeightsSettings(name=settings.weights.name)
    assert settings.execution.onnx_runtime == OnnxRuntimeOptions()
    section: object = yaml.safe_load(path.read_text(encoding="utf-8"))["detector"]
    assert isinstance(section, dict)
    # Every parameter is written out too, so Hydra overrides of any of them need no "+".
    written: object = cast("dict[str, object]", section)["parameters"]
    assert isinstance(written, dict)
    assert set(cast("dict[str, object]", written)) == set(vars(parameters))
    assert set(cast("dict[str, object]", section)) == {
        "backend",
        "parameters",
        "weights",
        "dataset_class_set",
        "execution",
        "post_processing",
    }
    assert cast("dict[str, object]", section)["weights"] == dataclasses.asdict(settings.weights)
    # Every ONNX Runtime option is written out at its default, so Hydra overrides of any of them need no "+".
    execution: dict[str, object] = cast("dict[str, dict[str, object]]", section)["execution"]
    assert set(execution) == {field.name for field in dataclasses.fields(RuntimeSettings)}
    assert execution["onnx_runtime"] == dataclasses.asdict(OnnxRuntimeOptions())


def test_objects365_presets_say_so() -> None:
    for name in ("detr/d_fine/large_obj365", "detr/lw_detr/tiny_objects365"):
        assert DETECTOR_PRESETS.load(name).dataset_class_set is DatasetClassSet.OBJECTS365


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
        + "  weights:\n"
        + "    name: my/detr\n"
        + "    license: Apache-2.0\n"
        + "    revision: 0123abc\n"
        + "  post_processing:\n"
        + "    confidence_threshold: 0.3\n"
        + "    class_names: [person, car]\n"
    )
    (tmp_path / "settings.yaml").write_text(document, encoding="utf-8")
    settings: DetectorSettings = DETECTOR_PRESETS.load_file(tmp_path / "settings.yaml")
    assert settings.weights == WeightsSettings(name="my/detr", license=License.APACHE_2_0, revision="0123abc")
    assert settings.parameters == {"family": "detr"}
    assert settings.dataset_class_set is None
    assert settings.post_processing == PostProcessing(confidence_threshold=0.3, class_names=("person", "car"))


def test_unknown_preset_keys_are_rejected(tmp_path: Path) -> None:
    settings_path: Path = tmp_path / "settings.yaml"
    settings_path.write_text(
        "detector:\n  backend: detr\n  parameters: {family: detr}\n  weights: {name: a/b}\n  threshold: 0.5\n",
        encoding="utf-8",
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
    with pytest.raises(ValueError, match="batch_size"):
        DetectorSettings(
            backend=DetectorBackend.DETR,
            parameters={"family": DetrFamily.DETR.value},
            weights=WeightsSettings(name="a/b"),
            execution=RuntimeSettings(batch_size=0),
        )


def test_parameters_are_checked_when_loading() -> None:
    def load(parameters: dict[str, object | None]) -> None:
        DetectorLoader.load(
            DetectorSettings(backend=DetectorBackend.DETR, parameters=parameters, weights=WeightsSettings(name="a/b"))
        )

    with pytest.raises(ValueError, match="family"):
        load({})
    with pytest.raises(ValueError, match="score_threshold"):
        load({"family": "detr", "score_threshold": 0.5})
    with pytest.raises(ValueError):
        load({"family": "yolox"})
