import dataclasses
import os
import subprocess
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import torch
from inference_engine import Device, OnnxAccelerator, OnnxRuntimeOptions, Precision, RuntimeKind, RuntimeSettings
from license_kit import IntendedUse, License, Obligation, UseAssessment, UsePolicy
from model_downloader import ModelDownloader, WeightsSettings
from object_detection_format import Coco80Class
from PIL import Image
from scripted_models import export_scripted

from object_detection import (
    DETECTION_WEIGHTS,
    DETECTOR_PRESETS,
    CustomClasses,
    DatasetClassSet,
    DetectionBatch,
    DetectionResult,
    DetectorBackend,
    DetectorLoader,
    DetectorSettings,
    ObjectDetector,
    PostProcessing,
)
from object_detection.backends.ultralytics.importer import UltralyticsImporter
from object_detection.backends.ultralytics.parameters import UltralyticsParameters

ORIENTATION_TAG: int = 0x0112
type Row = tuple[tuple[float, float, float, float], float, int]
"""Box as (x1, y1, x2, y2), confidence and class index the stub finds."""


class StubBoxes:
    """``Boxes`` of the library, with its column types."""

    def __init__(self, rows: Sequence[Row]) -> None:
        self.xyxy: torch.Tensor = torch.tensor([box for box, _, _ in rows]).reshape(-1, 4)
        self.conf: torch.Tensor = torch.tensor([confidence for _, confidence, _ in rows])
        self.cls: torch.Tensor = torch.tensor([float(class_index) for _, _, class_index in rows])

    def __len__(self) -> int:
        return len(self.conf)


class StubYolo:
    """
    Stands in for ``ultralytics.YOLO``: finds ``rows`` of each image in turn and records how it was called.
    """

    task: ClassVar[str] = "detect"
    names: ClassVar[dict[int, str]] = {}
    rows: ClassVar[list[list[Row]]] = []
    loaded: ClassVar[list[Path]] = []
    calls: ClassVar[list[dict[str, object]]] = []
    sources: ClassVar[list[Image.Image]] = []

    def __init__(self, model: Path) -> None:
        self.loaded.append(model)

    def predict(self, source: Sequence[Image.Image], **arguments: object) -> list[SimpleNamespace]:
        first: int = len(self.sources)
        self.sources.extend(source)
        self.calls.append(arguments)
        return [SimpleNamespace(boxes=StubBoxes(rows)) for rows in self.rows[first : first + len(source)]]


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Install a stub library and return its usage statistics object."""
    package: ModuleType = ModuleType("ultralytics")
    package.__spec__ = ModuleSpec("ultralytics", loader=None, is_package=True)
    package.__path__ = []
    statistics: SimpleNamespace = SimpleNamespace(enabled=True)
    events_module: ModuleType = ModuleType("ultralytics.utils.events")
    monkeypatch.setattr(package, "YOLO", StubYolo, raising=False)
    monkeypatch.setattr(events_module, "events", statistics, raising=False)
    monkeypatch.setitem(sys.modules, "ultralytics", package)
    monkeypatch.setitem(sys.modules, "ultralytics.utils", ModuleType("ultralytics.utils"))
    monkeypatch.setitem(sys.modules, "ultralytics.utils.events", events_module)
    monkeypatch.setattr(StubYolo, "names", dict(enumerate(Coco80Class.labels())))
    for name in ("rows", "loaded", "calls", "sources"):
        monkeypatch.setattr(StubYolo, name, [])
    return statistics


@pytest.fixture
def weights(tmp_path: Path) -> Path:
    path: Path = tmp_path / "model.onnx"
    path.touch()
    return path


def settings(weights: Path) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.ULTRALYTICS,
        parameters={"input_width": 640, "input_height": 384, "nms_iou_threshold": 0.6},
        weights=WeightsSettings(name=str(weights)),
        dataset_class_set=DatasetClassSet.COCO80,
        post_processing=PostProcessing(confidence_threshold=0.3, max_detections=2, class_names=("car", "person")),
        execution=RuntimeSettings(runtime=RuntimeKind.ONNX, device=Device.CPU, batch_size=2),
    )


@pytest.mark.usefixtures("events")
def test_detections_and_arguments(monkeypatch: pytest.MonkeyPatch, weights: Path) -> None:
    rows: list[list[Row]] = [
        [((1.0, 2.0, 30.0, 40.0), 0.5, 2), ((0.0, 0.0, 9.0, 9.0), 0.75, 0)],
        [],
        [((5.0, 5.0, 6.0, 7.0), 0.25, 0)],
    ]
    monkeypatch.setattr(StubYolo, "rows", rows)
    detector: ObjectDetector = DetectorLoader.load(settings(weights))
    batch: DetectionBatch = detector.detect_images([Image.new("RGB", (64, 48))] * 3)
    assert StubYolo.loaded == [weights]
    assert [len(result) for result in batch] == [2, 0, 1]
    np.testing.assert_allclose(batch.confidences, [0.75, 0.5, 0.25])
    np.testing.assert_allclose(batch.xyxy, [[0, 0, 9, 9], [1, 2, 30, 40], [5, 5, 6, 7]])
    assert batch.class_names == ("person", "car", "person")
    assert batch.class_set == Coco80Class
    assert len(StubYolo.calls) == 2
    assert StubYolo.calls[0] == {
        "conf": 0.3,
        "iou": 0.6,
        "max_det": 2,
        "classes": [2, 0],
        "imgsz": [384, 640],
        "rect": False,
        "device": "cpu",
        "quantize": None,
        "verbose": False,
    }


@pytest.mark.usefixtures("events")
def test_the_library_gets_the_same_pixels_from_tensors(monkeypatch: pytest.MonkeyPatch, weights: Path) -> None:
    nothing: list[list[Row]] = [[], []]
    monkeypatch.setattr(StubYolo, "rows", nothing)
    pixels: np.ndarray[tuple[int, ...], np.dtype[np.uint8]] = np.random.default_rng(0).integers(
        0, 256, (12, 20, 3), dtype=np.uint8
    )
    detector: ObjectDetector = DetectorLoader.load(settings(weights))
    assert not detector.detect_tensors([torch.from_numpy(pixels).permute(2, 0, 1)]).is_valid.any()
    detector.detect_images([Image.fromarray(pixels)])
    for source in StubYolo.sources:
        assert source.mode == "RGB"
        np.testing.assert_array_equal(np.asarray(source), pixels)


@pytest.mark.usefixtures("events")
def test_the_library_gets_the_pixels_as_they_are_stored(
    monkeypatch: pytest.MonkeyPatch, weights: Path, tmp_path: Path
) -> None:
    """The library turns images with an EXIF orientation, whose boxes would not fit the size of the result."""
    exif: Image.Exif = Image.Exif()
    exif[ORIENTATION_TAG] = 6
    Image.effect_noise((64, 48), 50).convert("RGB").save(tmp_path / "turned.jpg", exif=exif)
    nothing: list[list[Row]] = [[]]
    monkeypatch.setattr(StubYolo, "rows", nothing)
    with Image.open(tmp_path / "turned.jpg") as image:
        result: DetectionResult = DetectorLoader.load(settings(weights)).detect(image)
        (source,) = StubYolo.sources
        assert source.size == (result.image_size.width, result.image_size.height) == (64, 48)
        assert ORIENTATION_TAG not in source.getexif()
        np.testing.assert_array_equal(np.asarray(source), np.asarray(image))


@pytest.mark.usefixtures("events")
def test_upright_images_are_not_copied(monkeypatch: pytest.MonkeyPatch, weights: Path) -> None:
    nothing: list[list[Row]] = [[]]
    monkeypatch.setattr(StubYolo, "rows", nothing)
    image: Image.Image = Image.new("RGB", (64, 48))
    DetectorLoader.load(settings(weights)).detect(image)
    assert StubYolo.sources[0] is image


@pytest.mark.usefixtures("events")
def test_boxes_outside_the_image_are_no_detections(monkeypatch: pytest.MonkeyPatch, weights: Path) -> None:
    rows: list[list[Row]] = [[((0.0, 0.0, 0.0, 40.0), 0.9, 0), ((1.0, 2.0, 30.0, 40.0), 0.5, 2)]]
    monkeypatch.setattr(StubYolo, "rows", rows)
    result: DetectionResult = DetectorLoader.load(settings(weights)).detect(Image.new("RGB", (64, 48)))
    assert result.class_names == ("car",)


@pytest.mark.usefixtures("events")
def test_the_input_size_must_be_that_of_the_file(tmp_path: Path) -> None:
    """The library itself ignores the size it is asked for when the file has a fixed one."""
    path: Path = tmp_path / "model.onnx"
    export_scripted({"output": torch.zeros(1, 84, 5)}, (3, 384, 640), path)
    exported: DetectorSettings = settings(path)
    DetectorLoader.load(exported)
    with pytest.raises(ValueError, match="height 384 and width 640"):
        DetectorLoader.load(
            dataclasses.replace(exported, parameters={**exported.parameters, "input_height": 640, "input_width": 640})
        )


@pytest.mark.usefixtures("events")
def test_classes_of_the_model_are_checked_or_taken(monkeypatch: pytest.MonkeyPatch, weights: Path) -> None:
    of_dataset: DetectorSettings = settings(weights)
    own: DetectorSettings = dataclasses.replace(of_dataset, dataset_class_set=None, post_processing=PostProcessing())
    darknet_names: dict[int, str] = {**StubYolo.names, 3: "motorbike"}
    monkeypatch.setattr(StubYolo, "names", darknet_names)
    assert DetectorLoader.load(of_dataset).class_set == Coco80Class
    monkeypatch.setattr(StubYolo, "names", {**darknet_names, 0: "bicycle", 1: "person"})
    with pytest.raises(ValueError, match="0: bicycle"):
        DetectorLoader.load(of_dataset)
    monkeypatch.setattr(StubYolo, "names", {0: "helmet", 1: "vest"})
    with pytest.raises(ValueError, match="the 2 classes of the model are not the 80"):
        DetectorLoader.load(of_dataset)
    classes: object = DetectorLoader.load(own).class_set
    assert isinstance(classes, CustomClasses)
    assert classes.labels() == ("helmet", "vest")


@pytest.mark.usefixtures("events")
def test_models_of_other_tasks_are_refused(monkeypatch: pytest.MonkeyPatch, weights: Path) -> None:
    monkeypatch.setattr(StubYolo, "task", "segment")
    with pytest.raises(ValueError, match="task segment"):
        DetectorLoader.load(settings(weights))


def test_no_usage_data_is_sent(events: SimpleNamespace, weights: Path) -> None:
    DetectorLoader.load(settings(weights))
    assert events.enabled is False


def test_the_library_is_imported_with_its_side_effects_off(tmp_path: Path) -> None:
    """A fake library on disk records the environment it is imported in; the test process never sees it."""
    package: Path = tmp_path / "ultralytics"
    (package / "utils").mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import os\nos.environ['OMP_NUM_THREADS'] = '1'\nclass YOLO: pass\n", encoding="utf-8"
    )
    (package / "utils" / "__init__.py").write_text(
        "import os\nseen = {k: v for k, v in os.environ.items() if k.startswith(('YOLO_', 'ULTRALYTICS_'))}\n"
        + "assert os.path.isdir(seen['YOLO_CONFIG_DIR'])\n",
        encoding="utf-8",
    )
    (package / "utils" / "events.py").write_text("class Events: enabled = True\nevents = Events()\n", encoding="utf-8")
    script: str = (
        "import os\n"
        + "from object_detection.backends.ultralytics.importer import UltralyticsImporter\n"
        + "before = dict(os.environ)\n"
        + "UltralyticsImporter.model_type()\n"
        + "UltralyticsImporter.model_type()\n"
        + "assert dict(os.environ) == before\n"
        + "from ultralytics.utils import seen\n"
        + "from ultralytics.utils.events import events\n"
        + "assert not events.enabled\n"
        + "assert seen.pop('YOLO_CONFIG_DIR') != '/home/me/settings'\n"
        + "assert seen == UltralyticsImporter.ENVIRONMENT, seen\n"
    )
    environment: dict[str, str] = {name: value for name, value in os.environ.items() if name != "OMP_NUM_THREADS"}
    environment["PYTHONPATH"] = os.pathsep.join((str(tmp_path), environment.get("PYTHONPATH", "")))
    environment["YOLO_CONFIG_DIR"] = "/home/me/settings"
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=environment, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert UltralyticsImporter.ENVIRONMENT["YOLO_OFFLINE"] == "true"


def test_only_building_this_backend_needs_the_library(monkeypatch: pytest.MonkeyPatch, weights: Path) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    checked: DetectorSettings = settings(weights)
    UltralyticsParameters.from_settings(DETECTOR_PRESETS.load("ultralytics/yolo26n_coco"))
    assert "yolo26n" in DETECTION_WEIGHTS
    with pytest.raises(ModuleNotFoundError, match=r"object-detection\[ultralytics\]"):
        DetectorLoader.load(checked)


def test_the_package_works_without_the_library() -> None:
    script: str = (
        "import sys\n"
        + "sys.modules['ultralytics'] = None\n"
        + "import object_detection\n"
        + "import object_detection.backends.detr.detector\n"
        + "import object_detection.backends.rtmdet.detector\n"
        + "import object_detection.backends.yolox.detector\n"
        + "for name in object_detection.DETECTOR_PRESETS.names(): object_detection.DETECTOR_PRESETS.load(name)\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_settings_the_library_would_not_follow_are_refused(weights: Path) -> None:
    exported: DetectorSettings = settings(weights)
    with pytest.raises(ValueError, match="set runtime to onnx or pytorch"):
        UltralyticsParameters.from_settings(
            dataclasses.replace(exported, execution=dataclasses.replace(exported.execution, runtime=RuntimeKind.TRITON))
        )
    with pytest.raises(ValueError, match=r"needs a \.pt file"):
        UltralyticsParameters.from_settings(
            dataclasses.replace(
                exported, execution=dataclasses.replace(exported.execution, runtime=RuntimeKind.PYTORCH)
            )
        )
    with pytest.raises(ValueError, match="onnx_runtime"):
        UltralyticsParameters.from_settings(
            dataclasses.replace(
                exported,
                execution=dataclasses.replace(
                    exported.execution, onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)
                ),
            )
        )
    with pytest.raises(ValueError, match="yolo26n is an ONNX file"):
        UltralyticsParameters.from_settings(
            dataclasses.replace(
                DETECTOR_PRESETS.load("ultralytics/yolo26n_coco"),
                execution=dataclasses.replace(
                    DETECTOR_PRESETS.load("ultralytics/yolo26n_coco").execution, runtime=RuntimeKind.PYTORCH
                ),
            )
        )
    checkpoint: DetectorSettings = dataclasses.replace(
        exported,
        weights=WeightsSettings(name="best.pt"),
        execution=dataclasses.replace(exported.execution, runtime=RuntimeKind.PYTORCH),
    )
    with pytest.raises(ValueError, match="float32 or float16"):
        UltralyticsParameters.from_settings(
            dataclasses.replace(
                checkpoint, execution=dataclasses.replace(checkpoint.execution, precision=Precision.BFLOAT16)
            )
        )
    with pytest.raises(ValueError, match="multiples of 32"):
        UltralyticsParameters(input_width=100)
    with pytest.raises(ValueError, match="nms_iou_threshold"):
        UltralyticsParameters(nms_iou_threshold=-0.1)


def test_a_use_policy_sees_the_agpl() -> None:
    offered: IntendedUse = IntendedUse(
        is_commercial=False,
        is_research_only=True,
        is_used_for_ai_training=False,
        is_modified=False,
        is_combined=True,
        is_redistributed=True,
        is_offered_over_network=True,
    )
    downloader: ModelDownloader = ModelDownloader(
        use_policy=UsePolicy(intended_use=offered, is_unspecified_accepted=True)
    )
    assert DETECTION_WEIGHTS.get("yolo26n").weights_license is License.AGPL_3_0_ONLY
    assessment: UseAssessment = UseAssessment.of(
        downloader.check_use(DETECTION_WEIGHTS, WeightsSettings(name="yolo26n")), offered
    )
    obligations: set[Obligation] = {
        requirement.obligation for requirement in assessment.requirements if requirement.license.short_title == "AGPLv3"
    }
    assert {Obligation.SOURCE_DISCLOSURE, Obligation.SHARE_ALIKE} <= obligations
