import io
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch
from array_type import Int64Array
from hugging_face_account import HubSettings
from license_kit import UsePolicy
from PIL import Image

from object_detection import (
    DatasetLabelSet,
    DetectionBatch,
    DetectionResult,
    DetectorBackend,
    DetectorSettings,
    ImageSize,
    LabelSet,
    ObjectDetector,
    PostProcessing,
)
from object_detection.cli import DetectCommand
from object_detection.licensing import CheckpointLicensing
from object_detection.tensor_result import DetectionTensors


class StubDetector(ObjectDetector):
    BACKENDS: ClassVar[frozenset[DetectorBackend]] = frozenset(DetectorBackend)
    received_settings: ClassVar[list[DetectorSettings]] = []
    received_hub_settings: ClassVar[list[HubSettings | None]] = []

    @property
    def label_set(self) -> LabelSet:
        return DatasetLabelSet.COCO.label_set

    def _detect_mini_batch(
        self, images: Sequence[Image.Image], post_processing: PostProcessing, class_indices: Int64Array | None
    ) -> DetectionBatch:
        results: list[DetectionResult] = [
            DetectionResult.from_xyxy(
                xyxy=np.array([[0.0, 0.0, image.width / 2, image.height / 2]]),
                confidences=np.array([0.75]),
                class_indices=np.array([0], dtype=np.int64),
                label_set=self.label_set,
                image_size=ImageSize.from_image(image),
            )
            for image in images
        ]
        return DetectionBatch.from_results(results)

    def _detect_tensor_mini_batch(
        self, images: Sequence[torch.Tensor], post_processing: PostProcessing, class_indices: Int64Array | None
    ) -> DetectionTensors:
        raise NotImplementedError


@pytest.fixture(autouse=True)
def stub_build(monkeypatch: pytest.MonkeyPatch) -> None:
    def build(
        settings: DetectorSettings,
        *,
        hub_settings: HubSettings | None = None,
        use_policy: UsePolicy | None = None,
        licensing: CheckpointLicensing | None = None,
    ) -> ObjectDetector:
        StubDetector.received_settings.append(settings)
        StubDetector.received_hub_settings.append(hub_settings)
        return StubDetector(settings)

    StubDetector.received_settings.clear()
    StubDetector.received_hub_settings.clear()
    monkeypatch.setattr(DetectorSettings, "build", build)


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
    assert "d_fine/medium_coco" in output.splitlines()
    assert "rf_detr/base" in output.splitlines()


def test_writes_detections_of_every_file(tmp_path: Path) -> None:
    write_images(tmp_path / "in", ["a.png", "b.jpg"])
    output, warnings = run(tmp_path / "in", "--preset", "rt_detr/r18vd", "--output-directory", tmp_path / "out")
    assert warnings == ""
    assert output.splitlines()[0].endswith("a.png: 1 detections (1 person)")
    document: object = json.loads((tmp_path / "out" / "a.json").read_text(encoding="utf-8"))
    assert document == {
        "image": str(tmp_path / "in" / "a.png"),
        "width": 8,
        "height": 4,
        "label_set": "coco",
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
    run(tmp_path / "a.png", "--preset", "detr/resnet_50", "--box-format", "cxcywh", "--output-directory", tmp_path)
    document: object = json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    assert document["box_format"] == "cxcywh"
    assert document["detections"][0]["box"] == [2.0, 1.0, 4.0, 2.0]


def test_hub_options_reach_the_hub_settings(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    run(
        tmp_path / "a.png",
        "--preset",
        "detr/resnet_50",
        "--offline",
        "--hub-cache-directory",
        tmp_path / "cache",
        "--output-directory",
        tmp_path / "out",
    )
    assert StubDetector.received_hub_settings == [HubSettings(cache_directory=tmp_path / "cache", is_offline=True)]


def test_unusable_files_are_skipped(tmp_path: Path) -> None:
    write_images(tmp_path, ["good.png"])
    (tmp_path / "broken.png").write_bytes(b"not an image")
    output, warnings = run(tmp_path, "--preset", "detr/resnet_50", "--output-directory", tmp_path / "out")
    assert len(output.splitlines()) == 1
    assert "skipped 1 of 2" in warnings


def test_overrides_reach_the_settings(tmp_path: Path) -> None:
    write_images(tmp_path, ["a.png"])
    run(
        tmp_path / "a.png",
        "--weights",
        "my/model",
        "--backend",
        "d_fine",
        "--dataset-label-set",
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
    assert settings.weights_path == "my/model"
    assert settings.backend is DetectorBackend.D_FINE
    assert settings.dataset_label_set is DatasetLabelSet.OBJECTS365
    assert settings.post_processing == PostProcessing(
        confidence_threshold=0.25, max_detections=7, class_names=("Person", "Car"), nms_iou_threshold=0.6
    )
    assert settings.batch_size == 3


@pytest.mark.parametrize(
    "arguments",
    [
        ("--preset", "d_fine/medium_coco"),
        ("--preset", "d_fine/medium_coco", "--weights", "a/b", "--backend", "detr"),
        ("--weights", "a/b"),
        ("--preset", "d_fine/medium_coco", "--backend", "detr"),
        ("--preset", "d_fine/gigantic"),
        ("--preset", "d_fine/medium_coco", "--batch-size", "0"),
    ],
)
def test_invalid_arguments_exit_before_loading(tmp_path: Path, arguments: tuple[str, ...]) -> None:
    write_images(tmp_path, ["a.png"])
    output_arguments: tuple[str, ...] = (
        ()
        if arguments == ("--preset", "d_fine/medium_coco")
        else (
            "--output-directory",
            str(tmp_path / "out"),
        )
    )
    with pytest.raises(SystemExit):
        run(tmp_path / "a.png", *arguments, *output_arguments)
    assert StubDetector.received_settings == []


def test_repeated_output_names_are_rejected(tmp_path: Path) -> None:
    write_images(tmp_path / "one", ["a.png"])
    write_images(tmp_path / "two", ["a.jpg"])
    with pytest.raises(SystemExit):
        run(tmp_path, "--recursive", "--preset", "detr/resnet_50", "--output-directory", tmp_path / "out")
