import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from conftest import CheckpointFactory, coco_labels_of
from inference_engine.testing import InProcessTritonServer
from PIL import Image

from object_detection import (
    DatasetLabelSet,
    DetectionResult,
    DetectorBackend,
    DetectorSettings,
    Device,
    OnnxAccelerator,
    OnnxRuntimeOptions,
    PostProcessing,
    RuntimeKind,
    TritonProtocol,
)
from object_detection.exports import DetectorExportManifest, DetectorOnnxExporter

URL: str = "localhost:8000"
EXPORTABLE: list[DetectorBackend] = sorted(DetectorOnnxExporter.EXPORTABLE_BACKENDS)
IMAGES: list[Image.Image] = [
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (60, 80, 3), dtype=np.uint8)),
    Image.fromarray(np.random.default_rng(2).integers(0, 256, (90, 40, 3), dtype=np.uint8)),
    Image.fromarray(np.random.default_rng(3).integers(0, 256, (60, 80, 3), dtype=np.uint8)),
]


def torch_settings(directory: Path, backend: DetectorBackend) -> DetectorSettings:
    return DetectorSettings(
        backend=backend,
        weights_path=str(directory),
        dataset_label_set=DatasetLabelSet.COCO,
        device=Device.CPU,
        post_processing=PostProcessing(confidence_threshold=0.0, max_detections=6),
    )


def assert_same_detections(results: Sequence[DetectionResult], expected: Sequence[DetectionResult]) -> None:
    for result, expected_result in zip(results, expected, strict=True):
        assert len(result) == len(expected_result)
        np.testing.assert_allclose(result.confidences, expected_result.confidences, atol=1e-4)
        np.testing.assert_allclose(result.xyxy, expected_result.xyxy, atol=1e-2)
        assert result.class_indices.tolist() == expected_result.class_indices.tolist()


@pytest.fixture(scope="module")
def onnx_exports(checkpoint_factory: CheckpointFactory, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    directories: dict[str, Path] = {}
    for backend in EXPORTABLE:
        directories[backend.value] = tmp_path_factory.mktemp(f"{backend.value}_onnx")
        settings: DetectorSettings = torch_settings(checkpoint_factory(backend, coco_labels_of(backend)), backend)
        settings.export_onnx(directories[backend.value])
    return directories


@pytest.mark.parametrize("backend", EXPORTABLE)
def test_onnx_detector_matches_the_pytorch_detector(
    checkpoint_factory: CheckpointFactory, onnx_exports: dict[str, Path], backend: DetectorBackend
) -> None:
    settings: DetectorSettings = torch_settings(checkpoint_factory(backend, coco_labels_of(backend)), backend)
    directory: Path = onnx_exports[backend.value]
    manifest: DetectorExportManifest = DetectorExportManifest.read(directory)
    assert (manifest.backend, manifest.runtime, manifest.detector) == (backend, RuntimeKind.ONNX, "detector.onnx")
    for name in ("detector.onnx", "config.json", "preprocessor_config.json"):
        assert (directory / name).is_file()
    onnx_settings: DetectorSettings = dataclasses.replace(
        settings,
        weights_path=str(directory),
        runtime=RuntimeKind.ONNX,
        onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU),
    )
    assert_same_detections(onnx_settings.build().detect_images(IMAGES), settings.build().detect_images(IMAGES))


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_detector_matches_the_pytorch_detector(
    monkeypatch: pytest.MonkeyPatch, checkpoint_factory: CheckpointFactory, tmp_path: Path, protocol: TritonProtocol
) -> None:
    settings: DetectorSettings = torch_settings(
        checkpoint_factory(DetectorBackend.RF_DETR, "category_id_coco_placeholders"), DetectorBackend.RF_DETR
    )
    settings.export_triton(tmp_path, "rf_detr")
    server: InProcessTritonServer = InProcessTritonServer(
        tmp_path / DetectorExportManifest.TRITON_REPOSITORY_DIRECTORY, protocol, URL
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    triton_settings: DetectorSettings = dataclasses.replace(
        settings, weights_path=str(tmp_path), runtime=RuntimeKind.TRITON, triton_url=URL, triton_protocol=protocol
    )
    assert_same_detections(triton_settings.build().detect_images(IMAGES), settings.build().detect_images(IMAGES))
    assert set(server.requests) == {"rf_detr_detector"}


def test_exports_load_with_their_own_runtime_and_backend_only(onnx_exports: dict[str, Path]) -> None:
    directory: Path = onnx_exports[DetectorBackend.DETR.value]
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR, weights_path=str(directory), runtime=RuntimeKind.TRITON, triton_url=URL
    )
    with pytest.raises(ValueError, match="exported for runtime"):
        settings.build()
    with pytest.raises(ValueError, match="exported from a detr checkpoint"):
        dataclasses.replace(settings, backend=DetectorBackend.YOLOS, runtime=RuntimeKind.ONNX).build()


def test_unverified_families_and_exports_are_not_exported(
    checkpoint_factory: CheckpointFactory, tmp_path: Path
) -> None:
    settings: DetectorSettings = torch_settings(
        checkpoint_factory(DetectorBackend.D_FINE, "contiguous_coco_darknet_names"), DetectorBackend.D_FINE
    )
    with pytest.raises(ValueError, match="cannot be exported"):
        settings.export_onnx(tmp_path)
    with pytest.raises(ValueError, match="runtime"):
        dataclasses.replace(settings, runtime=RuntimeKind.ONNX).export_onnx(tmp_path)
