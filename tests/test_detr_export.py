import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import CheckpointFactory, coco_labels_of
from inference_engine import (
    Device,
    OnnxAccelerator,
    OnnxExportSettings,
    OnnxRuntimeOptions,
    RuntimeKind,
    RuntimeSettings,
    TritonProtocol,
)
from inference_engine.testing import InProcessTritonServer
from model_downloader import WeightsSettings
from PIL import Image
from scripted_models import ScriptedModel

from object_detection import (
    DatasetClassSet,
    DetectionResult,
    DetectorBackend,
    DetectorExporter,
    DetectorLoader,
    DetectorSettings,
    ObjectDetector,
    PostProcessing,
)
from object_detection.backends.detr import DetrFamily
from object_detection.backends.detr.detector import DetrDetector
from object_detection.backends.detr.export import ExportedDetrModels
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
        weights=WeightsSettings(name=str(directory)),
        dataset_class_set=DatasetClassSet.COCO80,
        post_processing=PostProcessing(confidence_threshold=0.0, max_detections=6),
        execution=RuntimeSettings(device=Device.CPU),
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
    exported_models: ExportedDetrModels = ExportedDetrModels.read(directory)
    assert (exported_models.family, exported_models.runtime, exported_models.detector) == (
        family,
        RuntimeKind.ONNX,
        "detector.onnx",
    )
    for name in ("detector.onnx", "config.json", "preprocessor_config.json"):
        assert (directory / name).is_file()
    onnx_settings: DetectorSettings = dataclasses.replace(
        settings,
        weights=WeightsSettings(name=str(directory)),
        execution=dataclasses.replace(
            settings.execution,
            runtime=RuntimeKind.ONNX,
            onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU),
        ),
    )
    assert_same_detections(
        DetectorLoader.load(onnx_settings).detect_images(IMAGES), DetectorLoader.load(settings).detect_images(IMAGES)
    )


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
        tmp_path / ExportedDetrModels.TRITON_REPOSITORY_DIRECTORY, protocol, URL
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    triton_settings: DetectorSettings = dataclasses.replace(
        settings,
        weights=WeightsSettings(name=str(tmp_path)),
        execution=dataclasses.replace(
            settings.execution, runtime=RuntimeKind.TRITON, triton_url=URL, triton_protocol=protocol
        ),
    )
    assert_same_detections(
        DetectorLoader.load(triton_settings).detect_images(IMAGES), DetectorLoader.load(settings).detect_images(IMAGES)
    )
    assert set(server.requests) == {"rf_detr_detector"}


def test_exports_load_with_their_own_runtime_and_family_only(onnx_exports: dict[str, Path]) -> None:
    directory: Path = onnx_exports[DetrFamily.DETR.value]
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": DetrFamily.DETR.value},
        weights=WeightsSettings(name=str(directory)),
        execution=RuntimeSettings(runtime=RuntimeKind.TRITON, triton_url=URL),
    )
    with pytest.raises(ValueError, match="exported for runtime"):
        DetectorLoader.load(settings)
    with pytest.raises(ValueError, match="exported from a detr checkpoint"):
        DetectorLoader.load(
            dataclasses.replace(
                settings,
                parameters={"family": "yolos"},
                execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX),
            )
        )


def test_unverified_families_and_exports_are_not_exported(
    checkpoint_factory: CheckpointFactory, tmp_path: Path
) -> None:
    settings: DetectorSettings = torch_settings(
        checkpoint_factory(DetrFamily.D_FINE, "contiguous_coco_darknet_names"), DetrFamily.D_FINE
    )
    with pytest.raises(ValueError, match="cannot be exported"):
        DetectorExporter().export(settings, tmp_path)
    with pytest.raises(ValueError, match="runtime"):
        DetectorExporter().export(
            dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX)),
            tmp_path,
        )


def test_checkpoints_whose_export_could_not_be_loaded_are_refused(
    checkpoint_factory: CheckpointFactory, tmp_path: Path
) -> None:
    directory: Path = checkpoint_factory(DetrFamily.DETR, "category_id_coco_placeholders")
    settings: DetectorSettings = dataclasses.replace(
        torch_settings(directory, DetrFamily.DETR), dataset_class_set=DatasetClassSet.OBJECTS365
    )
    with pytest.raises(ValueError, match="match the classes of objects365 neither"):
        DetectorExporter().export(settings, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_backends_without_checkpoints_to_export_are_refused(tmp_path: Path) -> None:
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.ULTRALYTICS,
        weights=WeightsSettings(name="yolo26n.pt"),
        dataset_class_set=DatasetClassSet.COCO80,
    )
    with pytest.raises(ValueError, match="backend ultralytics cannot be exported"):
        DetectorExporter().export(settings, tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_a_model_of_other_names_is_refused(checkpoint_factory: CheckpointFactory) -> None:
    family: DetrFamily = DetrFamily.YOLOS
    detector: ObjectDetector = DetectorLoader.load(
        torch_settings(checkpoint_factory(family, coco_labels_of(family)), family)
    )
    assert isinstance(detector, DetrDetector)
    with pytest.raises(ValueError, match="the model must map"):
        dataclasses.replace(detector, model=ScriptedModel({"output": torch.zeros(1, 1)}))
