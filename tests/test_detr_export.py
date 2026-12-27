import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from conftest import CheckpointFactory, coco_labels_of
from inference_engine import OnnxExportSettings
from inference_engine.testing import InProcessTritonServer
from PIL import Image

from object_detection import (
    DatasetClassSet,
    DetectionResult,
    DetectorBackend,
    DetectorExporter,
    DetectorSettings,
    Device,
    OnnxAccelerator,
    OnnxRuntimeOptions,
    PostProcessing,
    RuntimeKind,
    TritonProtocol,
)
from object_detection.backends.detr import DetrFamily
from object_detection.backends.detr.export import DetrExportManifest
from object_detection.backends.detr.export.onnx import DetrOnnxSource

URL: str = "localhost:8000"
EXPORTABLE: list[DetrFamily] = sorted(DetrOnnxSource.EXPORTABLE_FAMILIES)
IMAGES: list[Image.Image] = [
    Image.fromarray(np.random.default_rng(1).integers(0, 256, (60, 80, 3), dtype=np.uint8)),
    Image.fromarray(np.random.default_rng(2).integers(0, 256, (90, 40, 3), dtype=np.uint8)),
    Image.fromarray(np.random.default_rng(3).integers(0, 256, (60, 80, 3), dtype=np.uint8)),
]


def torch_settings(directory: Path, family: DetrFamily) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": family.value},
        weights=str(directory),
        dataset_class_set=DatasetClassSet.COCO80,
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
    for family in EXPORTABLE:
        directories[family.value] = tmp_path_factory.mktemp(f"{family.value}_onnx")
        settings: DetectorSettings = torch_settings(checkpoint_factory(family, coco_labels_of(family)), family)
        DetectorExporter().export(settings, directories[family.value])
    return directories


@pytest.mark.parametrize("family", EXPORTABLE)
def test_onnx_detector_matches_the_pytorch_detector(
    checkpoint_factory: CheckpointFactory, onnx_exports: dict[str, Path], family: DetrFamily
) -> None:
    settings: DetectorSettings = torch_settings(checkpoint_factory(family, coco_labels_of(family)), family)
    directory: Path = onnx_exports[family.value]
    manifest: DetrExportManifest = DetrExportManifest.read(directory)
    assert (manifest.family, manifest.runtime, manifest.detector) == (family, RuntimeKind.ONNX, "detector.onnx")
    for name in ("detector.onnx", "config.json", "preprocessor_config.json"):
        assert (directory / name).is_file()
    onnx_settings: DetectorSettings = dataclasses.replace(
        settings,
        weights=str(directory),
        runtime=RuntimeKind.ONNX,
        onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU),
    )
    assert_same_detections(onnx_settings.build().detect_images(IMAGES), settings.build().detect_images(IMAGES))


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_detector_matches_the_pytorch_detector(
    monkeypatch: pytest.MonkeyPatch, checkpoint_factory: CheckpointFactory, tmp_path: Path, protocol: TritonProtocol
) -> None:
    settings: DetectorSettings = torch_settings(
        checkpoint_factory(DetrFamily.RF_DETR, "category_id_coco_placeholders"), DetrFamily.RF_DETR
    )
    DetectorExporter().export(
        settings, tmp_path, OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="rf_detr")
    )
    server: InProcessTritonServer = InProcessTritonServer(
        tmp_path / DetrExportManifest.TRITON_REPOSITORY_DIRECTORY, protocol, URL
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    triton_settings: DetectorSettings = dataclasses.replace(
        settings, weights=str(tmp_path), runtime=RuntimeKind.TRITON, triton_url=URL, triton_protocol=protocol
    )
    assert_same_detections(triton_settings.build().detect_images(IMAGES), settings.build().detect_images(IMAGES))
    assert set(server.requests) == {"rf_detr_detector"}


def test_exports_load_with_their_own_runtime_and_family_only(onnx_exports: dict[str, Path]) -> None:
    directory: Path = onnx_exports[DetrFamily.DETR.value]
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": DetrFamily.DETR.value},
        weights=str(directory),
        runtime=RuntimeKind.TRITON,
        triton_url=URL,
    )
    with pytest.raises(ValueError, match="exported for runtime"):
        settings.build()
    with pytest.raises(ValueError, match="exported from a detr checkpoint"):
        dataclasses.replace(settings, parameters={"family": "yolos"}, runtime=RuntimeKind.ONNX).build()


def test_unverified_families_and_exports_are_not_exported(
    checkpoint_factory: CheckpointFactory, tmp_path: Path
) -> None:
    settings: DetectorSettings = torch_settings(
        checkpoint_factory(DetrFamily.D_FINE, "contiguous_coco_darknet_names"), DetrFamily.D_FINE
    )
    with pytest.raises(ValueError, match="cannot be exported"):
        DetectorExporter().export(settings, tmp_path)
    with pytest.raises(ValueError, match="runtime"):
        DetectorExporter().export(dataclasses.replace(settings, runtime=RuntimeKind.ONNX), tmp_path)


def test_backends_without_checkpoints_to_export_are_refused(tmp_path: Path) -> None:
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.ULTRALYTICS, weights="yolo26n.pt", dataset_class_set=DatasetClassSet.COCO80
    )
    with pytest.raises(ValueError, match="backend ultralytics cannot be exported"):
        DetectorExporter().export(settings, tmp_path / "export")
    assert not (tmp_path / "export").exists()
