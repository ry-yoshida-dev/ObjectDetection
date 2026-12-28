from pathlib import Path

import numpy as np
import pytest
import torch
from inference_engine import Device, OnnxExporter, RuntimeKind, RuntimeSettings
from license_kit import UNDECLARED_LICENSE
from model_downloader import WeightsSettings
from object_detection_format import PersonClass
from PIL import Image
from scripted_models import ScriptedModel

from object_detection import DatasetClassSet, DetectionBatch, DetectorBackend, DetectorLoader, DetectorSettings
from object_detection.backends.yolox.detector import YoloxDetector
from object_detection.backends.yolox.network import YoloxArchitecture, YoloxNetwork
from object_detection.backends.yolox.network.bottleneck import Bottleneck
from object_detection.backends.yolox.network.convolution import Convolution
from object_detection.backends.yolox.parameters import YoloxParameters
from object_detection.settings.post_processing import PostProcessing

# Parameters of every size with 80 classes, in millions, as the README of the YOLOX repository lists them.
PUBLISHED_MILLIONS: dict[YoloxArchitecture, float] = {
    YoloxArchitecture.NANO: 0.91,
    YoloxArchitecture.TINY: 5.06,
    YoloxArchitecture.S: 9.0,
    YoloxArchitecture.M: 25.3,
    YoloxArchitecture.L: 54.2,
    YoloxArchitecture.X: 99.1,
}


def settings(weights: Path | str, runtime: RuntimeKind, **parameters: str | None) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.YOLOX,
        parameters={"input_width": 96, "input_height": 64, **parameters},
        weights=WeightsSettings(name=str(weights)),
        dataset_class_set=DatasetClassSet.PERSON,
        post_processing=PostProcessing(confidence_threshold=0.0, max_detections=20),
        execution=RuntimeSettings(runtime=runtime, device=Device.CPU, batch_size=2),
    )


def images() -> list[Image.Image]:
    generator: np.random.Generator = np.random.default_rng(1)
    return [
        Image.fromarray(generator.integers(0, 256, (height, width, 3), dtype=np.uint8))
        for height, width in ((70, 90), (64, 96))
    ]


@pytest.fixture(scope="module")
def network() -> YoloxNetwork:
    torch.manual_seed(0)
    return YoloxNetwork(YoloxArchitecture.NANO, len(PersonClass)).eval()


@pytest.fixture(scope="module")
def checkpoint(network: YoloxNetwork, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Checkpoint in the layout the training code writes, with its optimizer."""
    path: Path = tmp_path_factory.mktemp("yolox") / "best_ckpt.pth.tar"
    torch.save({"start_epoch": 3, "model": network.state_dict(), "optimizer": {"state": {}}}, path)
    return path


@pytest.mark.parametrize("architecture", YoloxArchitecture)
def test_every_architecture_has_its_published_size(architecture: YoloxArchitecture) -> None:
    with torch.device("meta"):
        network: YoloxNetwork = YoloxNetwork(architecture, 80)
    count: int = sum(parameter.numel() for parameter in network.parameters())
    assert count / 1e6 == pytest.approx(PUBLISHED_MILLIONS[architecture], rel=0.01)


@pytest.mark.parametrize("pixel_format", ["raw_bgr", "imagenet_rgb"])
def test_a_checkpoint_detects_as_its_onnx_export(
    network: YoloxNetwork, checkpoint: Path, tmp_path: Path, pixel_format: str
) -> None:
    exported: Path = tmp_path / "model.onnx"
    OnnxExporter().export(
        network,
        {"images": torch.zeros(2, 3, 64, 96)},
        YoloxNetwork.OUTPUT_NAMES,
        {"images": {0: "batch"}},
        exported,
    )
    batches: list[DetectionBatch] = [
        DetectorLoader.load(checked).detect_images(images())
        for checked in (
            settings(checkpoint, RuntimeKind.PYTORCH, architecture="nano", pixel_format=pixel_format),
            settings(exported, RuntimeKind.ONNX, pixel_format=pixel_format),
        )
    ]
    assert len(batches[0].confidences) > 0
    np.testing.assert_allclose(batches[0].confidences, batches[1].confidences, atol=1e-5)
    np.testing.assert_allclose(batches[0].xyxy, batches[1].xyxy, atol=1e-2)


def test_the_imagenet_pixel_format_is_that_of_bytetrack() -> None:
    checked: DetectorSettings = settings("model.onnx", RuntimeKind.ONNX, pixel_format="imagenet_rgb")
    parameters: YoloxParameters = YoloxParameters.from_settings(checked)
    model: ScriptedModel = ScriptedModel({"output": torch.zeros(1, 96 + 24 + 6, 6)})
    YoloxDetector(
        settings=checked,
        class_set=PersonClass,
        parameters=parameters,
        model=model,
        license=UNDECLARED_LICENSE,
    ).detect(Image.new("RGB", (96, 32), (10, 20, 30)))
    (inputs,) = model.received
    for channel, value, mean, deviation in zip(
        inputs[0], (10, 20, 30), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), strict=True
    ):
        np.testing.assert_allclose(channel[:32].numpy(), (value / 255 - mean) / deviation, rtol=1e-4)
        np.testing.assert_allclose(channel[32:].numpy(), (114 / 255 - mean) / deviation, rtol=1e-4)


def test_weights_and_runtime_must_suit_each_other(checkpoint: Path) -> None:
    with pytest.raises(ValueError, match="set architecture"):
        DetectorLoader.load(settings(checkpoint, RuntimeKind.PYTORCH))
    with pytest.raises(ValueError, match="architecture is for checkpoints"):
        DetectorLoader.load(settings("model.onnx", RuntimeKind.ONNX, architecture="nano"))
    for weights in ("yolox-nano", "model.onnx"):
        with pytest.raises(ValueError, match="is an ONNX file"):
            DetectorLoader.load(settings(weights, RuntimeKind.PYTORCH, architecture="nano"))
    with pytest.raises(ValueError, match="is not YOLOX s with 1 classes"):
        DetectorLoader.load(settings(checkpoint, RuntimeKind.PYTORCH, architecture="s"))


def reference_convolution(layer: Convolution, features: torch.Tensor) -> torch.Tensor:
    """Write out the convolution, the normalization with the epsilon of the authors, and SiLU."""
    side: int = layer.conv.weight.shape[-1]
    convolved: torch.Tensor = torch.nn.functional.conv2d(features, layer.conv.weight, padding=side // 2)
    mean, variance, scale, shift = (
        values.reshape(1, -1, 1, 1)
        for values in (layer.bn.running_mean, layer.bn.running_var, layer.bn.weight, layer.bn.bias)
        if values is not None
    )
    normalized: torch.Tensor = (convolved - mean) / (variance + 1e-3).sqrt() * scale + shift
    return normalized * normalized.sigmoid()


@pytest.mark.parametrize("is_residual", [True, False])
def test_a_bottleneck_adds_its_input_where_residual(is_residual: bool) -> None:
    torch.manual_seed(0)
    bottleneck: Bottleneck = Bottleneck(4, is_residual=is_residual, is_depthwise=False).eval()
    assert isinstance(bottleneck.conv2, Convolution)
    for layer in (bottleneck.conv1, bottleneck.conv2):
        torch.nn.init.uniform_(layer.bn.weight)
        torch.nn.init.uniform_(layer.bn.bias)
        assert layer.bn.running_var is not None
        # Small, so that the epsilon matters.
        layer.bn.running_var.fill_(1e-3)
    features: torch.Tensor = torch.rand(2, 4, 5, 6)
    expected: torch.Tensor = reference_convolution(bottleneck.conv2, reference_convolution(bottleneck.conv1, features))
    torch.testing.assert_close(bottleneck(features), expected + features if is_residual else expected)
