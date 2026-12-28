import io
import json
import os
import pickle
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import ClassVar

import pytest
import torch
from array_type import Int64Array
from geometry import Box2DFormat, Boxes2D
from hugging_face_account import HubSettings
from image_tools import ImageSize
from inference_engine import RuntimeKind
from license_kit import UNDECLARED_LICENSE
from model_downloader import ModelDownloader, WeightsSettings
from object_detection_format import Coco80Class
from PIL import Image

from object_detection import (
    DatasetClassSet,
    DetectorLoader,
    DetectorSettings,
    ObjectDetector,
    PostProcessing,
    UnusableImageError,
)
from object_detection.backends.yolox.parameters import YoloxParameters
from object_detection.cli import DetectCommand
from object_detection.results.tensors import PaddedDetectionTensors


class StubDetector(ObjectDetector):
    """
    Finds ``rows`` in every image: a box relative to the image, a confidence and a class index each.
    """

    rows: ClassVar[list[tuple[tuple[float, float, float, float], float, int]]] = [((0.0, 0.0, 0.5, 0.5), 0.75, 0)]
    widest: ClassVar[int] = 100
    received_settings: ClassVar[list[DetectorSettings]] = []
    received_downloaders: ClassVar[list[ModelDownloader | None]] = []

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def _detect_mini_batch(
        self,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> PaddedDetectionTensors:
        for position, size in enumerate(image_sizes):
            if size.width > self.widest:
                raise UnusableImageError(f"width {size.width} is too much", (position,))
        rows: list[tuple[list[float], float, int]] = [
            ([left * size.width, top * size.height, right * size.width, bottom * size.height], confidence, class_index)
            for size in image_sizes
            for (left, top, right, bottom), confidence, class_index in self.rows
        ]
        shape: tuple[int, int] = (len(images), len(self.rows))
        return PaddedDetectionTensors(
            boxes=Boxes2D(torch.tensor([box for box, _, _ in rows]).reshape(*shape, 4), Box2DFormat.XYXY),
            confidences=torch.tensor([confidence for _, confidence, _ in rows]).reshape(shape),
            class_indices=torch.tensor([class_index for _, _, class_index in rows]).reshape(shape),
            class_set=self.class_set,
            image_sizes=tuple(image_sizes),
            is_valid=torch.ones(shape, dtype=torch.bool),
        )


@pytest.fixture(autouse=True)
def stub_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def load(settings: DetectorSettings, model_downloader: ModelDownloader | None = None) -> ObjectDetector:
        StubDetector.received_settings.append(settings)
        StubDetector.received_downloaders.append(model_downloader)
        return StubDetector(settings=settings, class_set=Coco80Class, license=UNDECLARED_LICENSE)

    StubDetector.received_settings.clear()
    StubDetector.received_downloaders.clear()
    monkeypatch.setattr(DetectorLoader, "load", load)


def write_images(directory: Path, names: Iterable[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.new("RGB", (8, 4)).save(directory / name)


def run(*arguments: str | Path) -> tuple[str, str]:
    output: io.StringIO = io.StringIO()
    warnings: io.StringIO = io.StringIO()
    DetectCommand.run([str(argument) for argument in arguments], output, warnings)
    return output.getvalue(), warnings.getvalue()


def test_list_presets() -> None:
    output, _ = run("--list-presets")
    assert "detr/d_fine/medium_coco" in output.splitlines()
    assert "detr/rf_detr/base" in output.splitlines()


def test_writes_detections_of_every_file(tmp_path: Path) -> None:
    write_images(tmp_path / "in", ["a.png", "b.jpg"])
    output, warnings = run(
        tmp_path / "in", "--preset", "detr/rt_detr/r18vd", "--output-directory", tmp_path / "new" / "out"
    )
    assert warnings == ""
    assert output.splitlines()[0].endswith("a.png: 1 detections (1 person)")
    document: object = json.loads((tmp_path / "new" / "out" / "a.json").read_text(encoding="utf-8"))
    assert document == {
        "image": str(tmp_path / "in" / "a.png"),
        "width": 8,
        "height": 4,
        "class_set": "coco80",
        "box_format": "xyxy",
        "detections": [
            {
                "class_name": "person",
                "class_index": 0,
                "category_id": 1,
                "confidence": 0.75,
                "box": [0.0, 0.0, 4.0, 2.0],
            }
        ],
    }


def test_boxes_are_written_in_the_requested_format(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    run(tmp_path / "a.png", "--preset", "detr/detr/resnet_50", "--box-format", "cxcywh", "--output-directory", tmp_path)
    document: object = json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    assert document["box_format"] == "cxcywh"
    assert document["detections"][0]["box"] == [2.0, 1.0, 4.0, 2.0]


def test_hub_options_reach_the_model_downloader(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    run(
        tmp_path / "a.png",
        "--preset",
        "detr/detr/resnet_50",
        "--offline",
        "--hub-cache-directory",
        tmp_path / "cache",
        "--output-directory",
        tmp_path / "out",
    )
    assert StubDetector.received_downloaders == [
        ModelDownloader(hub_settings=HubSettings(cache_directory=str(tmp_path / "cache"), is_offline=True))
    ]


def test_unusable_files_are_skipped(tmp_path: Path) -> None:
    write_images(tmp_path, ["good.png"])
    (tmp_path / "broken.png").write_bytes(b"not an image")
    output, warnings = run(tmp_path, "--preset", "detr/detr/resnet_50", "--output-directory", tmp_path / "out")
    assert len(output.splitlines()) == 1
    assert "skipped 1 of 2" in warnings


@pytest.mark.parametrize("batch_size", ["1", "2", "8"])
def test_images_the_model_cannot_take_are_skipped(tmp_path: Path, batch_size: str) -> None:
    write_images(tmp_path, ["a.png", "c.png", "e.png"])
    for name in ("b.png", "d.png"):
        Image.new("RGB", (101, 1)).save(tmp_path / name)
    (tmp_path / "broken.png").write_bytes(b"not an image")
    output, warnings = run(
        tmp_path,
        *("--preset", "detr/yolos/tiny", "--batch-size", batch_size, "--output-directory", tmp_path / "out"),
    )
    assert [Path(line.split(": ")[0]).name for line in output.splitlines()] == ["a.png", "c.png", "e.png"]
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["a.json", "c.json", "e.json"]
    for name in ("b.png", "d.png"):
        assert f"skipping {tmp_path / name}: width 101 is too much" in warnings
    assert "skipped 3 of 6" in warnings


def test_an_output_file_is_refused_before_loading(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", "--preset", "detr/yolos/tiny", "--output-directory", tmp_path / "a.png")
    assert StubDetector.received_settings == []


def test_an_output_directory_that_cannot_be_made_is_refused_before_loading(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    read_only: Path = tmp_path / "read_only"
    read_only.mkdir(mode=0o500)
    directories: list[Path] = [tmp_path / "a.png" / "out"]
    # The superuser may write everywhere.
    if not os.access(read_only, os.W_OK):
        directories += [read_only, read_only / "out"]
    for directory in directories:
        with pytest.raises(SystemExit):
            run(tmp_path / "a.png", "--preset", "detr/yolos/tiny", "--output-directory", directory)
    assert StubDetector.received_settings == []


@pytest.mark.parametrize(("first", "second"), [("Cat", "cat"), ("\u304c", "\u304b\u3099")])
def test_names_the_file_system_takes_for_the_same_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], first: str, second: str
) -> None:
    write_images(tmp_path / "one", [f"{first}.png"])
    write_images(tmp_path / "two", [f"{second}.png"])
    is_case_ignored: bool = (tmp_path / "ONE").exists()
    arguments: list[str | Path] = [tmp_path / "one", tmp_path / "two", "--preset", "detr/yolos/tiny"]
    arguments += ["--output-directory", tmp_path / "out"]
    if is_case_ignored:
        with pytest.raises(SystemExit):
            run(*arguments)
        assert "would overwrite each other's output" in capsys.readouterr().err
        assert StubDetector.received_settings == []
    else:
        run(*arguments)
        assert len(list((tmp_path / "out").iterdir())) == 2


def test_nms_option_suppresses_overlapping_boxes_of_a_class(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        StubDetector,
        "rows",
        [((0.0, 0.0, 0.5, 1.0), 0.875, 0), ((0.0, 0.0, 0.5, 0.75), 0.75, 0), ((0.0, 0.0, 0.5, 1.0), 0.625, 2)],
    )
    write_images(tmp_path, ["a.png"])
    arguments: tuple[str | Path, ...] = (
        tmp_path / "a.png",
        "--preset",
        "detr/detr/resnet_50",
        "--output-directory",
        tmp_path,
    )
    assert run(*arguments)[0].endswith("3 detections (2 person, 1 car)\n")
    assert run(*arguments, "--nms-iou-threshold", "0.6")[0].endswith("2 detections (1 person, 1 car)\n")
    assert run(*arguments, "--nms-iou-threshold", "0.8")[0].endswith("3 detections (2 person, 1 car)\n")


def test_overrides_reach_the_settings(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    run(
        tmp_path / "a.png",
        "--weights",
        "my/model",
        "--backend",
        "detr",
        "--parameters",
        "family=d_fine",
        "--revision",
        "v1",
        "--dataset-class-set",
        "objects365",
        "--classes",
        "Person",
        "Car",
        "--confidence-threshold",
        "0.25",
        "--max-detections",
        "7",
        "--nms-iou-threshold",
        "0.6",
        "--batch-size",
        "3",
        "--device",
        "cpu",
        "--output-directory",
        tmp_path / "out",
    )
    settings: DetectorSettings = StubDetector.received_settings[0]
    assert settings.weights == WeightsSettings(name="my/model", revision="v1")
    assert settings.parameters == {"family": "d_fine"}
    assert settings.dataset_class_set is DatasetClassSet.OBJECTS365
    assert settings.post_processing == PostProcessing(
        confidence_threshold=0.25, max_detections=7, class_names=("Person", "Car")
    )
    assert settings.execution.batch_size == 3


def test_onnx_files_are_named_with_their_runtime(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    run(
        tmp_path / "a.png",
        "--weights",
        "helmets.onnx",
        "--backend",
        "yolox",
        "--runtime",
        "onnx",
        "--parameters",
        "input_width=640",
        "input_height=384",
        "class_names=[helmet,vest]",
        "--output-directory",
        tmp_path / "out",
    )
    (settings,) = StubDetector.received_settings
    assert settings.execution.runtime is RuntimeKind.ONNX
    assert YoloxParameters.from_settings(settings) == YoloxParameters(
        input_width=640, input_height=384, class_names=("helmet", "vest")
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ("--preset", "detr/d_fine/medium_coco"),
        ("--preset", "detr/d_fine/medium_coco", "--weights", "a/b", "--backend", "detr"),
        ("--weights", "a/b"),
        ("--preset", "detr/d_fine/medium_coco", "--parameters", "family=detr"),
        ("--preset", "detr/d_fine/medium_coco", "--backend", "detr"),
        ("--preset", "yolox/nano_coco", "--runtime", "onnx"),
        ("--preset", "detr/d_fine/medium_coco", "--revision", "main"),
        ("--preset", "detr/d_fine/gigantic"),
        ("--preset", "detr/d_fine/medium_coco", "--batch-size", "0"),
        ("--preset", "detr/d_fine/medium_coco", "--nms-iou-threshold", "1.5"),
    ],
)
def test_invalid_arguments_exit_before_loading(tmp_path: Path, arguments: tuple[str, ...]) -> None:
    write_images(tmp_path, ["a.png"])
    output_arguments: tuple[str, ...] = (
        ()
        if arguments == ("--preset", "detr/d_fine/medium_coco")
        else (
            "--output-directory",
            str(tmp_path / "out"),
        )
    )
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", *arguments, *output_arguments)
    assert StubDetector.received_settings == []


@pytest.mark.parametrize(
    "arguments",
    [
        ("--weights", "a/b", "--backend", "detr"),
        ("--weights", "a/b", "--backend", "detr", "--parameters", "family=unknown"),
        ("--weights", "yolox-nano", "--backend", "yolox", "--dataset-class-set", "coco80"),
        ("--weights", "missing.onnx", "--backend", "yolox", "--dataset-class-set", "coco80", "--runtime", "onnx")
        + ("--parameters", "input_width=64", "input_height=64"),
    ],
)
def test_weights_that_cannot_be_loaded_exit_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: tuple[str, ...]
) -> None:
    monkeypatch.undo()
    write_images(tmp_path, ["a.png"])
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", *arguments, "--output-directory", tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            FileNotFoundError(2, "No such file or directory", "missing.yaml"),
            "No such file or directory: 'missing.yaml'",
        ),
        (KeyError("unknown class 'dragon'"), "error: unknown class 'dragon'"),
        (RuntimeError("CUDA was requested but is not available."), "CUDA was requested but is not available."),
        (ModuleNotFoundError("the library is not installed", name="ultralytics"), "the library is not installed"),
        (ValueError(), "ValueError()"),
        (pickle.UnpicklingError("invalid load key"), "UnpicklingError: invalid load key"),
    ],
)
def test_why_loading_failed_is_told(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    message: str,
) -> None:
    def load(settings: DetectorSettings, model_downloader: ModelDownloader | None = None) -> ObjectDetector:
        raise error

    monkeypatch.setattr(DetectorLoader, "load", load)
    write_images(tmp_path, ["a.png"])
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", "--preset", "detr/detr/resnet_50", "--output-directory", tmp_path / "out")
    assert capsys.readouterr().err.rstrip().endswith(message)


def test_repeated_output_names_are_rejected(tmp_path: Path) -> None:
    write_images(tmp_path / "one", ["a.png"])
    write_images(tmp_path / "two", ["a.jpg"])
    with pytest.raises(SystemExit):
        run(tmp_path, "--recursive", "--preset", "detr/detr/resnet_50", "--output-directory", tmp_path / "out")
