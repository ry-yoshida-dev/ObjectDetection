import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from inference_engine import Device, RuntimeKind, RuntimeSettings
from license_kit import UNDECLARED_LICENSE
from model_downloader import WeightsSettings
from object_detection_format import PersonClass
from PIL import Image
from scripted_models import ScriptedModel, export_scripted

from object_detection import (
    DETECTOR_PRESETS,
    DatasetClassSet,
    DetectionBatch,
    DetectionResult,
    DetectorBackend,
    DetectorLoader,
    DetectorSettings,
    PostProcessing,
)
from object_detection.backends.rtmdet.detector import RtmdetDetector
from object_detection.backends.rtmdet.parameters import RtmdetParameters

# mean and std of the data_preprocessor in configs/rtmdet/rtmdet_l_8xb32-300e_coco.py of mmdetection, for BGR.
MEAN: tuple[float, float, float] = (103.53, 116.28, 123.675)
STANDARD_DEVIATION: tuple[float, float, float] = (57.375, 57.12, 58.395)


def detector(model: ScriptedModel, post_processing: PostProcessing) -> RtmdetDetector:
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.RTMDET,
        parameters={"input_width": 64, "input_height": 64},
        weights=WeightsSettings(name="model.onnx"),
        dataset_class_set=DatasetClassSet.PERSON,
        post_processing=post_processing,
        execution=RuntimeSettings(runtime=RuntimeKind.ONNX, device=Device.CPU, batch_size=2),
    )
    return RtmdetDetector(
        settings=settings,
        class_set=PersonClass,
        parameters=RtmdetParameters.from_settings(settings),
        model=model,
        license=UNDECLARED_LICENSE,
    )


def outputs(rows: list[list[list[float]]]) -> dict[str, torch.Tensor]:
    dets: torch.Tensor = torch.tensor(rows)
    return {"dets": dets, "labels": torch.zeros(dets.shape[:2], dtype=torch.int64)}


def test_boxes_are_mapped_back_to_each_image() -> None:
    # Input pixels; a model pads its rows with zeros.
    model: ScriptedModel = ScriptedModel(
        outputs(
            [
                [[8.0, 4.0, 16.0, 12.0, 0.6], [0.0, 0.0, 70.0, 20.0, 0.9], [0.0, 0.0, 0.0, 0.0, 0.0]],
                [[2.0, 4.0, 6.0, 8.0, 0.8], [1.0, 1.0, 5.0, 5.0, 0.2], [0.0, 0.0, 0.0, 0.0, 0.0]],
            ]
        )
    )
    # 128x64 becomes 64x32, at 0.5; 33x100 becomes 21.12x64, rounded to 21x64.
    batch: DetectionBatch = detector(model, PostProcessing(confidence_threshold=0.0, max_detections=2)).detect_images(
        [Image.new("RGB", (128, 64)), Image.new("RGB", (33, 100))]
    )
    np.testing.assert_allclose(batch[0].xyxy, [[0, 0, 128, 40], [16, 8, 32, 24]], atol=1e-4)
    np.testing.assert_allclose(batch[0].confidences, [0.9, 0.6], atol=1e-6)
    scale: list[float] = [33 / 21, 100 / 64] * 2
    np.testing.assert_allclose(
        batch[1].xyxy, np.array([[2, 4, 6, 8], [1, 1, 5, 5]], dtype=np.float64) * scale, atol=1e-4
    )
    assert batch.class_set == PersonClass
    assert set(batch.class_names) == {"person"}


def test_images_are_standardized_with_the_training_statistics() -> None:
    model: ScriptedModel = ScriptedModel(outputs([[[0.0, 0.0, 1.0, 1.0, 0.9]]]))
    detector(model, PostProcessing()).detect(Image.new("RGB", (64, 32), (10, 20, 30)))
    (images,) = model.received
    for channel, value, mean, deviation in zip(images[0], (30, 20, 10), MEAN, STANDARD_DEVIATION, strict=True):
        np.testing.assert_allclose(channel[:32].numpy(), (value - mean) / deviation, rtol=1e-4)
        np.testing.assert_allclose(channel[32:].numpy(), (114 - mean) / deviation, rtol=1e-4, atol=1e-5)


def test_an_image_without_detections() -> None:
    model: ScriptedModel = ScriptedModel(outputs([[[0.0] * 5] * 3]))
    result: DetectionResult = detector(model, PostProcessing(confidence_threshold=0.0)).detect(
        Image.new("RGB", (64, 64))
    )
    assert len(result) == 0


def test_other_models_are_refused() -> None:
    with pytest.raises(ValueError, match="the model must return"):
        detector(ScriptedModel({"output": torch.zeros(1, 1, 5)}), PostProcessing())
    with pytest.raises(ValueError, match="dets must have shape"):
        detector(ScriptedModel({"dets": torch.zeros(1, 1, 6), "labels": torch.zeros(1, 1)}), PostProcessing()).detect(
            Image.new("RGB", (64, 64))
        )


def test_the_packaged_weights_know_people_only() -> None:
    for name in ("rtmdet/nano_person", "rtmdet/m_person"):
        assert DETECTOR_PRESETS.load(name).dataset_class_set is DatasetClassSet.PERSON
    with pytest.raises(KeyError, match="car"):
        detector(ScriptedModel(outputs([[[0.0] * 5]])), PostProcessing(class_names=("car",)))


def test_checkpoints_are_refused() -> None:
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.RTMDET,
        parameters={"input_width": 64, "input_height": 64},
        weights=WeightsSettings(name="model.pth"),
        dataset_class_set=DatasetClassSet.PERSON,
    )
    with pytest.raises(ValueError, match="set runtime to onnx or triton"):
        RtmdetParameters.from_settings(settings)


def test_a_file_of_one_image_and_one_size(tmp_path: Path) -> None:
    path: Path = tmp_path / "end2end.onnx"
    export_scripted(outputs([[[8.0, 4.0, 16.0, 12.0, 0.6]]]), (3, 64, 64), path)
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.RTMDET,
        parameters={"input_width": 64, "input_height": 64},
        weights=WeightsSettings(name=str(path)),
        dataset_class_set=DatasetClassSet.PERSON,
        execution=RuntimeSettings(runtime=RuntimeKind.ONNX, device=Device.CPU, batch_size=16),
    )
    batch: DetectionBatch = DetectorLoader.load(settings).detect_images([Image.new("RGB", (64, 64))] * 3)
    np.testing.assert_allclose(batch.xyxy, [[8, 4, 16, 12]] * 3, atol=1e-4)
    with pytest.raises(ValueError, match="only takes images of height 64 and width 64"):
        DetectorLoader.load(dataclasses.replace(settings, parameters={"input_width": 64, "input_height": 96}))
