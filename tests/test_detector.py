import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import CheckpointFactory, coco_labels_of, load_id2label
from image_container import ChannelOrder, ImageContainer
from PIL import Image
from tiny_checkpoints import build_model, save_processor

from object_detection import (
    DatasetLabelSet,
    DetectionBatch,
    DetectionResult,
    DetectorBackend,
    DetectorSettings,
    Device,
    LabelLayout,
    ObjectDetector,
    PostProcessing,
)
from object_detection.backends.detr import DetrDetector
from object_detection.tensor_result import DetectionTensors

EVERY_CLASS: PostProcessing = PostProcessing(confidence_threshold=0.0, max_detections=8)


def images() -> list[Image.Image]:
    generator: np.random.Generator = np.random.default_rng(0)
    return [
        Image.fromarray(generator.integers(0, 256, (60, 80, 3), dtype=np.uint8)),
        Image.fromarray(generator.integers(0, 256, (90, 40, 3), dtype=np.uint8)),
        Image.fromarray(generator.integers(0, 256, (60, 80), dtype=np.uint8)),
    ]


def coco_settings(directory: Path, backend: DetectorBackend) -> DetectorSettings:
    return DetectorSettings(
        backend=backend,
        weights_path=str(directory),
        dataset_label_set=DatasetLabelSet.COCO,
        device=Device.CPU,
        batch_size=2,
        post_processing=EVERY_CLASS,
    )


def assert_same_detections(results: Sequence[DetectionResult], expected: Sequence[DetectionResult]) -> None:
    for result, expected_result in zip(results, expected, strict=True):
        assert len(result) == len(expected_result)
        np.testing.assert_allclose(result.confidences, expected_result.confidences, atol=1e-5)
        np.testing.assert_allclose(result.xyxy, expected_result.xyxy, atol=1e-3)
        assert result.class_indices.tolist() == expected_result.class_indices.tolist()


@pytest.mark.parametrize("backend", list(DetectorBackend))
def test_every_backend_detects_in_coco_categories(
    checkpoint_factory: CheckpointFactory, backend: DetectorBackend
) -> None:
    detector: ObjectDetector = coco_settings(checkpoint_factory(backend, coco_labels_of(backend)), backend).build()
    assert isinstance(detector, DetrDetector)
    assert detector.label_set is DatasetLabelSet.COCO.label_set
    results: DetectionBatch = detector.detect_images(images())
    assert [result.image_size.width for result in results] == [80, 40, 80]
    for result in results:
        assert 0 < len(result) <= 8
        assert np.all(np.diff(result.confidences) <= 0)
        assert result.xyxy[:, [0, 2]].max() <= result.image_size.width
        assert result.xyxy[:, [1, 3]].max() <= result.image_size.height


@pytest.mark.parametrize("backend", [DetectorBackend.D_FINE, DetectorBackend.DETR, DetectorBackend.YOLOS])
def test_results_do_not_depend_on_the_batch(checkpoint_factory: CheckpointFactory, backend: DetectorBackend) -> None:
    detector: ObjectDetector = coco_settings(checkpoint_factory(backend, coco_labels_of(backend)), backend).build()
    batched: DetectionBatch = detector.detect_images(images())
    one_by_one: list[DetectionResult] = [detector.detect(image) for image in images()]
    assert_same_detections(batched, one_by_one)


def test_streams_and_containers_give_the_same_detections(checkpoint_factory: CheckpointFactory) -> None:
    detector: ObjectDetector = coco_settings(
        checkpoint_factory(DetectorBackend.RT_DETR, "contiguous_coco_darknet_names"), DetectorBackend.RT_DETR
    ).build()
    expected: DetectionBatch = detector.detect_images(images())
    bgr_containers = [
        ImageContainer.register(
            image=np.ascontiguousarray(np.asarray(image.convert("RGB"))[..., ::-1]), channel_order=ChannelOrder.BGR
        )
        for image in images()
    ]
    assert_same_detections(list(detector.iter_detect_images(iter(bgr_containers))), expected)


def test_mini_batches_stream_as_batches(checkpoint_factory: CheckpointFactory) -> None:
    settings: DetectorSettings = coco_settings(
        checkpoint_factory(DetectorBackend.D_FINE, coco_labels_of(DetectorBackend.D_FINE)), DetectorBackend.D_FINE
    )
    detector: ObjectDetector = dataclasses.replace(settings, batch_size=2).build()
    expected: DetectionBatch = detector.detect_images(images())
    batches: list[DetectionBatch] = list(detector.iter_detect_batches(iter(images())))
    assert [len(batch) for batch in batches] == [2, 1]
    joined: DetectionBatch = DetectionBatch.concatenate(batches)
    np.testing.assert_array_equal(joined.offsets, expected.offsets)
    np.testing.assert_array_equal(joined.box_values, expected.box_values)
    assert_same_detections(joined, detector.detect_images(images()).to_results())


def test_class_filter_of_settings_and_of_a_call(checkpoint_factory: CheckpointFactory) -> None:
    directory: Path = checkpoint_factory(DetectorBackend.RF_DETR, "category_id_coco_placeholders")
    settings: DetectorSettings = dataclasses.replace(
        coco_settings(directory, DetectorBackend.RF_DETR),
        post_processing=dataclasses.replace(EVERY_CLASS, class_names=("person",)),
    )
    detector: ObjectDetector = settings.build()
    people: DetectionResult = detector.detect(images()[0])
    assert set(people.class_names) == {"person"}
    assert set(people.category_ids.tolist()) == {1}
    cars: DetectionResult = detector.detect(images()[0], dataclasses.replace(EVERY_CLASS, class_names=("car",)))
    assert set(cars.class_names) == {"car"}
    with pytest.raises(KeyError, match="unicorn"):
        detector.detect(images()[0], PostProcessing(class_names=("unicorn",)))


def test_unknown_class_in_settings_fails_when_built(checkpoint_factory: CheckpointFactory) -> None:
    directory: Path = checkpoint_factory(DetectorBackend.RT_DETR, "contiguous_coco_darknet_names")
    settings: DetectorSettings = dataclasses.replace(
        coco_settings(directory, DetectorBackend.RT_DETR), post_processing=PostProcessing(class_names=("unicorn",))
    )
    with pytest.raises(KeyError, match="unicorn"):
        settings.build()


def test_checkpoints_of_one_dataset_report_comparable_classes(checkpoint_factory: CheckpointFactory) -> None:
    contiguous: DetectionResult = (
        coco_settings(
            checkpoint_factory(DetectorBackend.D_FINE, "contiguous_coco_darknet_names"), DetectorBackend.D_FINE
        )
        .build()
        .detect(images()[0])
    )
    by_category_id: DetectionResult = (
        coco_settings(
            checkpoint_factory(DetectorBackend.LW_DETR, "category_id_coco_reserved_names"), DetectorBackend.LW_DETR
        )
        .build()
        .detect(images()[0])
    )
    for result in (contiguous, by_category_id):
        assert result.label_set is DatasetLabelSet.COCO.label_set
        np.testing.assert_array_equal(result.category_ids, result.label_set.category_ids[result.class_indices])


def test_objects365_checkpoints_map_both_layouts(checkpoint_factory: CheckpointFactory) -> None:
    for backend, labels, layout in (
        (DetectorBackend.D_FINE, "category_id_objects365_leading_none", LabelLayout.CATEGORY_ID),
        (DetectorBackend.LW_DETR, "contiguous_objects365_trailing_na", LabelLayout.CONTIGUOUS_INDEX),
    ):
        settings: DetectorSettings = dataclasses.replace(
            coco_settings(checkpoint_factory(backend, labels), backend), dataset_label_set=DatasetLabelSet.OBJECTS365
        )
        detector: ObjectDetector = settings.build()
        assert isinstance(detector, DetrDetector)
        assert detector.label_map.layout is layout
        assert detector.detect(images()[0]).label_set.name == "objects365"


def test_custom_checkpoints_use_their_own_labels(checkpoint_factory: CheckpointFactory, tmp_path: Path) -> None:
    torch.manual_seed(0)
    build_model(DetectorBackend.RT_DETR, {0: "helmet", 1: "vest"}).save_pretrained(tmp_path)
    save_processor(DetectorBackend.RT_DETR, tmp_path)
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.RT_DETR, weights_path=str(tmp_path), device=Device.CPU, post_processing=EVERY_CLASS
    )
    result: DetectionResult = settings.build().detect(images()[0])
    assert result.label_set.name == str(tmp_path)
    assert set(result.class_names) <= {"helmet", "vest"}
    with pytest.raises(ValueError, match="do not match the label set 'coco'"):
        dataclasses.replace(settings, dataset_label_set=DatasetLabelSet.COCO).build()


def test_checkpoint_of_another_backend_is_rejected(checkpoint_factory: CheckpointFactory) -> None:
    directory: Path = checkpoint_factory(DetectorBackend.DETR, "category_id_coco_placeholders")
    with pytest.raises(ValueError, match="model_type 'detr'"):
        coco_settings(directory, DetectorBackend.YOLOS).build()


def test_checkpoint_without_focal_loss_is_rejected(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = build_model(DetectorBackend.RT_DETR, load_id2label("contiguous_coco_darknet_names"))
    model.config.use_focal_loss = False
    model.save_pretrained(tmp_path)
    save_processor(DetectorBackend.RT_DETR, tmp_path)
    with pytest.raises(ValueError, match="focal loss"):
        coco_settings(tmp_path, DetectorBackend.RT_DETR).build()


def test_pickled_weights_are_refused(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = build_model(DetectorBackend.DETR, load_id2label("category_id_coco_placeholders"))
    torch.save(model.state_dict(), tmp_path / "pytorch_model.bin")
    model.config.save_pretrained(tmp_path)
    save_processor(DetectorBackend.DETR, tmp_path)
    assert not (tmp_path / "model.safetensors").exists()
    with pytest.raises(OSError, match="safetensors"):
        coco_settings(tmp_path, DetectorBackend.DETR).build()


def test_configuration_without_labels_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "detr"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no id2label"):
        coco_settings(tmp_path, DetectorBackend.DETR).build()


def test_empty_input_is_rejected(checkpoint_factory: CheckpointFactory) -> None:
    detector: ObjectDetector = coco_settings(
        checkpoint_factory(DetectorBackend.DETR, "category_id_coco_placeholders"), DetectorBackend.DETR
    ).build()
    with pytest.raises(ValueError, match="at least one image"):
        detector.detect_images([])


def image_tensors() -> list[torch.Tensor]:
    return [torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).contiguous() for image in images()]


@pytest.mark.parametrize(
    "backend", [DetectorBackend.D_FINE, DetectorBackend.RF_DETR, DetectorBackend.DETR, DetectorBackend.YOLOS]
)
def test_tensor_detection_equals_detection_of_images(
    checkpoint_factory: CheckpointFactory, backend: DetectorBackend
) -> None:
    detector: ObjectDetector = coco_settings(checkpoint_factory(backend, coco_labels_of(backend)), backend).build()
    tensors: DetectionTensors = detector.detect_tensors(image_tensors())
    assert len(tensors) == 3
    assert tensors.device == torch.device("cpu")
    assert [size.width for size in tensors.image_sizes] == [80, 40, 80]
    assert_same_detections(tensors.to_results(), detector.detect_images(images()))


def test_tensor_detection_of_a_batch_tensor_with_suppression(checkpoint_factory: CheckpointFactory) -> None:
    detector: ObjectDetector = coco_settings(
        checkpoint_factory(DetectorBackend.RT_DETR, "contiguous_coco_darknet_names"), DetectorBackend.RT_DETR
    ).build()
    post_processing: PostProcessing = dataclasses.replace(EVERY_CLASS, nms_iou_threshold=0.3)
    same_size: list[torch.Tensor] = [image_tensors()[0], image_tensors()[2]]
    tensors: DetectionTensors = detector.detect_tensors(torch.stack(same_size), post_processing)
    expected: DetectionBatch = detector.detect_images([images()[0], images()[2]], post_processing)
    assert_same_detections(tensors.to_results(), expected)
    assert tensors.packed().counts().tolist() == [len(result) for result in expected]


def test_invalid_image_tensors_are_rejected(checkpoint_factory: CheckpointFactory) -> None:
    detector: ObjectDetector = coco_settings(
        checkpoint_factory(DetectorBackend.DETR, "category_id_coco_placeholders"), DetectorBackend.DETR
    ).build()
    with pytest.raises(ValueError, match="at least one image"):
        detector.detect_tensors([])
    with pytest.raises(ValueError, match="uint8"):
        detector.detect_tensors([torch.zeros(3, 8, 8)])
    with pytest.raises(ValueError, match=r"\(3, H, W\)"):
        detector.detect_tensors([torch.zeros(8, 8, 3, dtype=torch.uint8)])
    with pytest.raises(ValueError, match=r"\(B, 3, H, W\)"):
        detector.detect_tensors(torch.zeros(3, 8, 8, dtype=torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_tensor_detection_stays_on_cuda(checkpoint_factory: CheckpointFactory) -> None:
    directory: Path = checkpoint_factory(DetectorBackend.D_FINE, "contiguous_coco_darknet_names")
    detector: ObjectDetector = dataclasses.replace(
        coco_settings(directory, DetectorBackend.D_FINE), device=Device.CUDA
    ).build()
    tensors: DetectionTensors = detector.detect_tensors([image.cuda() for image in image_tensors()])
    assert tensors.device.type == "cuda"
    assert tensors.packed().roi_boxes().device.type == "cuda"
    reference: DetectionBatch = coco_settings(directory, DetectorBackend.D_FINE).build().detect_images(images())
    assert_same_detections(tensors.to_results(), reference)
