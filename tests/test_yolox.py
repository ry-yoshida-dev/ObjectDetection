import dataclasses
import math
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import pytest
import torch
from image_tools import ImageSize
from inference_engine import Device, RuntimeKind, RuntimeSettings, TritonProtocol
from inference_engine.testing import InProcessTritonServer
from license_kit import UNDECLARED_LICENSE
from model_downloader import ModelDownloader, WeightsSettings
from object_detection_format import Coco80Class
from PIL import Image
from scripted_models import ScriptedModel, export_scripted

from object_detection import (
    DatasetClassSet,
    DetectionBatch,
    DetectionResult,
    DetectorBackend,
    DetectorLoader,
    DetectorSettings,
    ObjectDetector,
    PostProcessing,
)
from object_detection.backends.yolox.detector import YoloxDetector
from object_detection.backends.yolox.grid import YoloxGrid
from object_detection.backends.yolox.parameters import YoloxParameters

INPUT: ImageSize = ImageSize(width=96, height=64)
CLASS_NAMES: tuple[str, ...] = ("helmet", "vest", "glove")
type Row = tuple[tuple[float, float, float, float], float, int]
"""Box as (x1, y1, x2, y2), confidence and class index of one detection."""


def cells() -> list[tuple[int, int, int]]:
    """List stride, column and row of every cell, by plain loops over the three grids."""
    return [
        (stride, column, row)
        for stride in (8, 16, 32)
        for row in range(INPUT.height // stride)
        for column in range(INPUT.width // stride)
    ]


def settings(
    post_processing: PostProcessing, *, batch_size: int = 1, **parameters: float | bool | str | None
) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.YOLOX,
        parameters={
            "input_width": INPUT.width,
            "input_height": INPUT.height,
            "class_names": list(CLASS_NAMES),
            **parameters,
        },
        weights=WeightsSettings(name="model.onnx"),
        post_processing=post_processing,
        execution=RuntimeSettings(runtime=RuntimeKind.ONNX, device=Device.CPU, batch_size=batch_size),
    )


def detector(checked: DetectorSettings, model: ScriptedModel) -> YoloxDetector:
    parameters: YoloxParameters = YoloxParameters.from_settings(checked)
    return YoloxDetector(
        settings=checked,
        class_set=parameters.class_set(checked),
        parameters=parameters,
        model=model,
        license=UNDECLARED_LICENSE,
    )


def random_predictions(image_count: int) -> torch.Tensor:
    generator: torch.Generator = torch.Generator().manual_seed(7)
    predictions: torch.Tensor = torch.rand(image_count, len(cells()), 5 + len(CLASS_NAMES), generator=generator)
    predictions[..., 2:4] = predictions[..., 2:4] * 2.0 - 0.5
    return predictions


def reference(
    predictions: torch.Tensor, image_size: ImageSize, options: PostProcessing, *, agnostic: bool
) -> list[Row]:
    """Decode, threshold and suppress the boxes touching one image with scalar arithmetic only."""
    scale: float = min(INPUT.width / image_size.width, INPUT.height / image_size.height)
    rows: list[Row] = []
    cell_values: list[list[float]] = cast("list[list[float]]", predictions.tolist())
    for (stride, column, row), values in zip(cells(), cell_values, strict=True):
        center_x, center_y = (values[0] + column) * stride, (values[1] + row) * stride
        width, height = math.exp(values[2]) * stride, math.exp(values[3]) * stride
        class_index: int = max(range(len(CLASS_NAMES)), key=lambda index: values[5 + index])
        confidence: float = values[4] * values[5 + class_index]
        if confidence >= options.confidence_threshold:
            x1, y1 = (center_x - width / 2) / scale, (center_y - height / 2) / scale
            x2, y2 = x1 + width / scale, y1 + height / scale
            if x1 < image_size.width and y1 < image_size.height and x2 > 0 and y2 > 0:
                rows.append(((x1, y1, x2, y2), confidence, class_index))
    kept: list[Row] = []
    for candidate in sorted(rows, key=lambda item: -item[1]):
        if all(
            (not agnostic and candidate[2] != better[2]) or overlap(candidate[0], better[0]) <= 0.45 for better in kept
        ):
            kept.append(candidate)
    return [
        (
            (
                min(max(box[0], 0.0), image_size.width),
                min(max(box[1], 0.0), image_size.height),
                min(max(box[2], 0.0), image_size.width),
                min(max(box[3], 0.0), image_size.height),
            ),
            confidence,
            class_index,
        )
        for box, confidence, class_index in kept[: options.max_detections]
    ]


def overlap(first: Sequence[float], second: Sequence[float]) -> float:
    width: float = min(first[2], second[2]) - max(first[0], second[0])
    height: float = min(first[3], second[3]) - max(first[1], second[1])
    if width <= 0 or height <= 0:
        return 0.0
    areas: float = sum((box[2] - box[0]) * (box[3] - box[1]) for box in (first, second))
    return width * height / (areas - width * height)


def assert_rows(result: DetectionResult, expected: list[Row]) -> None:
    assert len(result) == len(expected)
    np.testing.assert_allclose(result.xyxy, [box for box, _, _ in expected], atol=1e-3)
    np.testing.assert_allclose(result.confidences, [confidence for _, confidence, _ in expected], atol=1e-5)
    assert result.class_indices.tolist() == [class_index for _, _, class_index in expected]


def test_the_grid_decodes_every_cell() -> None:
    grid: YoloxGrid = YoloxGrid(INPUT)
    assert grid.cell_count == len(cells())
    predictions: torch.Tensor = random_predictions(2)[..., :4]
    decoded: torch.Tensor = grid.decode(predictions)
    for image in range(2):
        for index, (stride, column, row) in enumerate(cells()):
            dx, dy, log_width, log_height = cast("list[float]", predictions[image, index].tolist())
            expected: list[float] = [
                (dx + column) * stride,
                (dy + row) * stride,
                math.exp(log_width) * stride,
                math.exp(log_height) * stride,
            ]
            np.testing.assert_allclose(decoded[image, index].numpy(), expected, rtol=1e-5)


@pytest.mark.parametrize("agnostic", [True, False])
def test_detections_equal_a_plain_reference(agnostic: bool) -> None:
    options: PostProcessing = PostProcessing(confidence_threshold=0.35, max_detections=12)
    sizes: list[ImageSize] = [ImageSize(width=80, height=60), ImageSize(width=150, height=90)]
    predictions: torch.Tensor = random_predictions(2)
    batch: DetectionBatch = detector(
        settings(options, batch_size=2, is_nms_class_agnostic=agnostic), ScriptedModel({"output": predictions})
    ).detect_images([Image.new("RGB", (size.width, size.height)) for size in sizes])
    for image, size in enumerate(sizes):
        expected: list[Row] = reference(predictions[image], size, options, agnostic=agnostic)
        assert 1 < len(expected) <= 12
        assert_rows(batch[image], expected)


def test_images_are_resized_in_bgr() -> None:
    model: ScriptedModel = ScriptedModel({"output": random_predictions(2)})
    detector(settings(PostProcessing(), batch_size=2), model).detect_images(
        [Image.new("RGB", (48, 64), (10, 20, 30)), Image.new("RGB", (30, 7), (10, 20, 30))]
    )
    (images,) = model.received
    assert images.shape == (2, 3, INPUT.height, INPUT.width)
    # 48x64 keeps its size; 30x7 is enlarged 3.2 times to 96x22.4, whose fraction is cut off.
    for image, (width, height) in zip(images, [(48, 64), (96, 22)], strict=True):
        for channel, value in zip(image, (30, 20, 10), strict=True):
            assert (channel[:height, :width] == value).all()
            assert (channel[height:] == 114).all() and (channel[:, width:] == 114).all()


def test_tensors_give_the_same_detections_as_images() -> None:
    generator: np.random.Generator = np.random.default_rng(3)
    pixels: np.ndarray[tuple[int, ...], np.dtype[np.uint8]] = generator.integers(0, 256, (45, 70, 3), dtype=np.uint8)
    options: PostProcessing = PostProcessing(confidence_threshold=0.3)
    models: list[ScriptedModel] = [ScriptedModel({"output": random_predictions(1)}) for _ in range(2)]
    from_image: DetectionBatch = detector(settings(options), models[0]).detect_images([Image.fromarray(pixels)])
    from_tensor: DetectionBatch = (
        detector(settings(options), models[1]).detect_tensors([torch.from_numpy(pixels).permute(2, 0, 1)]).to_batch()
    )
    assert torch.equal(models[0].received[0], models[1].received[0])
    np.testing.assert_array_equal(from_image.xyxy, from_tensor.xyxy)
    np.testing.assert_array_equal(from_image.confidences, from_tensor.confidences)


def test_only_the_wanted_classes_are_detected() -> None:
    options: PostProcessing = PostProcessing(confidence_threshold=0.2, class_names=("Vest",))
    result: DetectionResult = detector(settings(options), ScriptedModel({"output": random_predictions(1)})).detect(
        Image.new("RGB", (96, 64))
    )
    assert len(result) > 0
    assert set(result.class_names) == {"vest"}


def test_an_image_without_detections() -> None:
    result: DetectionResult = detector(
        settings(PostProcessing()), ScriptedModel({"output": torch.zeros(1, len(cells()), 8)})
    ).detect(Image.new("RGB", (96, 64)))
    assert len(result) == 0


def test_a_model_for_other_classes_or_sizes_is_refused() -> None:
    with pytest.raises(ValueError, match="3 classes"):
        detector(settings(PostProcessing()), ScriptedModel({"output": torch.zeros(1, len(cells()), 85)})).detect(
            Image.new("RGB", (96, 64))
        )


def test_parameters_are_checked() -> None:
    with pytest.raises(ValueError, match="multiples of 32"):
        YoloxParameters(input_width=100, input_height=64)
    with pytest.raises(ValueError, match="nms_iou_threshold"):
        YoloxParameters(input_width=96, input_height=64, nms_iou_threshold=1.5)


def onnx_settings(weights: Path) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.YOLOX,
        parameters={"input_width": 32, "input_height": 32, "triton_model_name": "yolox"},
        weights=WeightsSettings(name=str(weights)),
        dataset_class_set=DatasetClassSet.COCO80,
        execution=RuntimeSettings(runtime=RuntimeKind.ONNX, device=Device.CPU, batch_size=1),
    )


@pytest.fixture(scope="module")
def onnx_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One car of confidence 0.9 in the middle of the input, in the folder layout a Triton server reads."""
    predictions: torch.Tensor = torch.zeros(1, 16 + 4 + 1, 85)
    predictions[0, -1, :5] = torch.tensor([0.5, 0.5, math.log(0.5), math.log(0.25), 1.0])
    predictions[0, -1, 5 + Coco80Class.CAR] = 0.9
    path: Path = tmp_path_factory.mktemp("triton") / "yolox" / "1" / "model.onnx"
    export_scripted({"output": predictions}, (3, 32, 32), path)
    return path


@pytest.fixture(scope="module")
def three_image_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    predictions: torch.Tensor = torch.zeros(3, 16 + 4 + 1, 85)
    predictions[:, -1, :5] = torch.tensor([0.5, 0.5, math.log(0.5), math.log(0.25), 1.0])
    predictions[range(3), -1, range(5, 8)] = 0.9
    path: Path = tmp_path_factory.mktemp("three") / "model.onnx"
    export_scripted({"output": predictions}, (3, 32, 32), path)
    return path


def assert_car(batch: DetectionBatch) -> None:
    assert [len(result) for result in batch] == [1, 1]
    assert batch.class_names == ("car", "car") and batch.class_set == Coco80Class
    np.testing.assert_allclose(batch.xyxy, [[16, 24, 48, 40], [8, 12, 24, 20]], atol=1e-4)


def test_an_onnx_file_is_run(onnx_file: Path) -> None:
    images: list[Image.Image] = [Image.new("RGB", (64, 64)), Image.new("RGB", (32, 32))]
    assert_car(DetectorLoader.load(onnx_settings(onnx_file)).detect_images(images))


def test_a_triton_server_runs_the_same_file(onnx_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    protocol: TritonProtocol = TritonProtocol.HTTP
    server: InProcessTritonServer = InProcessTritonServer(onnx_file.parents[2], protocol, "localhost:8000")
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    checked: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.YOLOX,
        parameters={"input_width": 32, "input_height": 32, "triton_model_name": "yolox"},
        weights=WeightsSettings(name="yolox-nano"),
        dataset_class_set=DatasetClassSet.COCO80,
        execution=RuntimeSettings(runtime=RuntimeKind.TRITON, batch_size=1),
    )
    images: list[Image.Image] = [Image.new("RGB", (64, 64)), Image.new("RGB", (32, 32))]
    assert_car(DetectorLoader.load(checked, ModelDownloader()).detect_images(images))
    assert set(server.requests) == {"yolox"}


def test_a_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="neither weights of the catalog nor an existing path"):
        DetectorLoader.load(onnx_settings(tmp_path / "missing.onnx"))


def test_a_file_of_one_image_runs_whatever_the_batch_size(onnx_file: Path) -> None:
    checked: DetectorSettings = onnx_settings(onnx_file)
    loaded: ObjectDetector = DetectorLoader.load(
        dataclasses.replace(checked, execution=dataclasses.replace(checked.execution, batch_size=16))
    )
    assert loaded.settings.execution.batch_size == 1
    assert_car(loaded.detect_images([Image.new("RGB", (64, 64)), Image.new("RGB", (32, 32))]))


@pytest.mark.parametrize("image_count", [1, 2, 3, 4])
@pytest.mark.parametrize("batch_size", [1, 2, 16])
def test_a_file_of_three_images_runs_on_any_number(three_image_file: Path, image_count: int, batch_size: int) -> None:
    checked: DetectorSettings = onnx_settings(three_image_file)
    loaded: ObjectDetector = DetectorLoader.load(
        dataclasses.replace(checked, execution=dataclasses.replace(checked.execution, batch_size=batch_size))
    )
    batch: DetectionBatch = loaded.detect_images([Image.new("RGB", (32, 32))] * image_count)
    # The file finds an object of class 0 in the first image it is given, 1 in the second and 2 in the third.
    assert batch.class_indices.tolist() == [index % min(batch_size, 3) for index in range(image_count)]
    assert batch.image_indices.tolist() == list(range(image_count))


def test_the_input_size_must_be_that_of_the_file(onnx_file: Path) -> None:
    checked: DetectorSettings = onnx_settings(onnx_file)
    with pytest.raises(ValueError, match=r"model\.onnx only takes images of height 32 and width 32.*got 32 and 64"):
        DetectorLoader.load(dataclasses.replace(checked, parameters={**checked.parameters, "input_width": 64}))


def test_a_file_may_write_open_sides_as_minus_one(onnx_file: Path, tmp_path: Path) -> None:
    model: onnx.ModelProto = onnx.load(onnx_file)
    sides: Sequence[onnx.TensorShapeProto.Dimension] = model.graph.input[0].type.tensor_type.shape.dim
    for side in (sides[0], sides[2], sides[3]):
        side.dim_value = -1
    path: Path = tmp_path / "open.onnx"
    onnx.save(model, path)
    checked: DetectorSettings = onnx_settings(path)
    loaded: ObjectDetector = DetectorLoader.load(
        dataclasses.replace(checked, execution=dataclasses.replace(checked.execution, batch_size=16))
    )
    assert loaded.settings.execution.batch_size == 16
    assert len(loaded.detect(Image.new("RGB", (32, 32)))) == 1


def test_a_missing_extra_is_named(onnx_file: Path) -> None:
    script: str = (
        "import sys\n"
        + "from importlib.abc import MetaPathFinder\n"
        + "class Hidden(MetaPathFinder):\n"
        + "    def find_spec(self, name, path, target=None):\n"
        + "        if name.split('.')[0] in ('onnx', 'onnxruntime'): raise ModuleNotFoundError(name)\n"
        + "import inference_engine.runtimes.onnx.model_runtime as runtime\n"
        + "runtime.find_spec = lambda name: None\n"
        + "sys.meta_path.insert(0, Hidden())\n"
        + "from object_detection import DetectorBackend, DetectorLoader, DetectorSettings, DatasetClassSet\n"
        + "from inference_engine import RuntimeKind, RuntimeSettings\n"
        + "from model_downloader import WeightsSettings\n"
        + "DetectorLoader.load(DetectorSettings(backend=DetectorBackend.YOLOX,\n"
        + "    parameters={'input_width': 32, 'input_height': 32}, weights=WeightsSettings(name=sys.argv[1]),\n"
        + "    dataset_class_set=DatasetClassSet.COCO80, execution=RuntimeSettings(runtime=RuntimeKind.ONNX)))\n"
    )
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script, str(onnx_file)], capture_output=True, text=True, check=False
    )
    assert "inference-engine[onnx]" in completed.stderr.splitlines()[-1]
