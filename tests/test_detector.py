import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import UInt8Array
from conftest import CheckpointFactory, coco_labels_of, load_id2label
from image_container import ChannelOrder, ImageContainer, ImageInput
from inference_engine import Device, Precision, RuntimeSettings
from model_downloader import WeightsSettings
from object_detection_format import Coco80Class, Objects365Class
from PIL import Image
from tiny_checkpoints import build_model, save_processor
from transformers import PreTrainedModel

from object_detection import (
    CustomClass,
    CustomClasses,
    DatasetClassSet,
    DetectionBatch,
    DetectionResult,
    DetectorBackend,
    DetectorLoader,
    DetectorSettings,
    ObjectDetector,
    PostProcessing,
    UnusableImageError,
)
from object_detection.backends.detr import DetrFamily
from object_detection.backends.detr.detector import DetrDetector
from object_detection.results.tensors import PaddedDetectionTensors

EVERY_CLASS: PostProcessing = PostProcessing(confidence_threshold=0.0, max_detections=8)


def images() -> list[Image.Image]:
    generator: np.random.Generator = np.random.default_rng(0)
    return [
        Image.fromarray(generator.integers(0, 256, (60, 80, 3), dtype=np.uint8)),
        Image.fromarray(generator.integers(0, 256, (90, 40, 3), dtype=np.uint8)),
        Image.fromarray(generator.integers(0, 256, (60, 80), dtype=np.uint8)),
    ]


def coco_settings(directory: Path, family: DetrFamily) -> DetectorSettings:
    return DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": family.value},
        weights=WeightsSettings(name=str(directory)),
        dataset_class_set=DatasetClassSet.COCO80,
        post_processing=EVERY_CLASS,
        execution=RuntimeSettings(device=Device.CPU, batch_size=2),
    )


def assert_same_detections(results: Sequence[DetectionResult], expected: Sequence[DetectionResult]) -> None:
    for result, expected_result in zip(results, expected, strict=True):
        assert len(result) == len(expected_result)
        np.testing.assert_allclose(result.confidences, expected_result.confidences, atol=1e-5)
        np.testing.assert_allclose(result.xyxy, expected_result.xyxy, atol=1e-3)
        assert result.class_indices.tolist() == expected_result.class_indices.tolist()


@pytest.mark.parametrize("size", [(300, 1), (1, 300)])
def test_an_image_too_elongated_to_resize_is_named(
    checkpoint_factory: CheckpointFactory, size: tuple[int, int]
) -> None:
    family: DetrFamily = DetrFamily.YOLOS
    settings: DetectorSettings = coco_settings(checkpoint_factory(family, coco_labels_of(family)), family)
    detector: ObjectDetector = DetectorLoader.load(
        dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, batch_size=3))
    )
    message: str = f"width {size[0]} and height {size[1]}"
    with pytest.raises(UnusableImageError, match=message) as raised:
        detector.detect_images([Image.new("RGB", size), images()[0], Image.new("RGB", size)])
    assert raised.value.positions == (0, 2)
    with pytest.raises(ValueError, match=message):
        detector.detect_tensors([torch.zeros(3, size[1], size[0], dtype=torch.uint8)])


def test_unusable_images_are_told_by_their_positions_among_all(checkpoint_factory: CheckpointFactory) -> None:
    family: DetrFamily = DetrFamily.YOLOS
    detector: ObjectDetector = DetectorLoader.load(
        coco_settings(checkpoint_factory(family, coco_labels_of(family)), family)
    )
    sizes: list[tuple[int, int]] = [(40, 40), (40, 40), (40, 40), (300, 1)]
    with pytest.raises(UnusableImageError) as raised:
        detector.detect_images([Image.new("RGB", size) for size in sizes])
    assert raised.value.positions == (3,)
    with pytest.raises(UnusableImageError) as raised:
        detector.detect_tensors([torch.zeros(3, height, width, dtype=torch.uint8) for width, height in sizes])
    assert raised.value.positions == (3,)


def test_dab_detr_is_refused_in_half_precision(checkpoint_factory: CheckpointFactory) -> None:
    """``transformers`` cannot run it: the first image would fail with a mismatch of dtypes."""
    family: DetrFamily = DetrFamily.DAB_DETR
    checked: DetectorSettings = coco_settings(checkpoint_factory(family, coco_labels_of(family)), family)
    for precision in (Precision.FLOAT16, Precision.BFLOAT16):
        with pytest.raises(ValueError, match="only runs in float32"):
            DetectorLoader.load(
                dataclasses.replace(checked, execution=dataclasses.replace(checked.execution, precision=precision))
            )


@pytest.mark.parametrize("family", list(DetrFamily))
def test_every_family_detects_coco_classes(checkpoint_factory: CheckpointFactory, family: DetrFamily) -> None:
    detector: ObjectDetector = DetectorLoader.load(
        coco_settings(checkpoint_factory(family, coco_labels_of(family)), family)
    )
    assert isinstance(detector, DetrDetector)
    assert detector.class_set == Coco80Class
    assert detector.device == torch.device("cpu")
    results: DetectionBatch = detector.detect_images(images())
    assert [result.image_size.width for result in results] == [80, 40, 80]
    for result in results:
        assert 0 < len(result) <= 8
        assert np.all(np.diff(result.confidences) <= 0)
        assert result.xyxy[:, [0, 2]].max() <= result.image_size.width
        assert result.xyxy[:, [1, 3]].max() <= result.image_size.height


@pytest.mark.parametrize("family", [DetrFamily.D_FINE, DetrFamily.DETR, DetrFamily.YOLOS])
def test_results_do_not_depend_on_the_batch(checkpoint_factory: CheckpointFactory, family: DetrFamily) -> None:
    detector: ObjectDetector = DetectorLoader.load(
        coco_settings(checkpoint_factory(family, coco_labels_of(family)), family)
    )
    batched: DetectionBatch = detector.detect_images(images())
    one_by_one: list[DetectionResult] = [detector.detect(image) for image in images()]
    assert_same_detections(batched, one_by_one)


def test_streams_and_containers_give_the_same_detections(checkpoint_factory: CheckpointFactory) -> None:
    detector: ObjectDetector = DetectorLoader.load(
        coco_settings(checkpoint_factory(DetrFamily.RT_DETR, "contiguous_coco_darknet_names"), DetrFamily.RT_DETR)
    )
    expected: DetectionBatch = detector.detect_images(images())
    bgr_containers: list[ImageInput] = [
        ImageContainer.register(
            image=np.ascontiguousarray(np.asarray(image.convert("RGB"))[..., ::-1]), channel_order=ChannelOrder.BGR
        )
        for image in images()
    ]
    assert_same_detections(list(detector.iter_detect_images(iter(bgr_containers))), expected)


def test_images_reach_the_model_as_opaque_8_bit_rgb(checkpoint_factory: CheckpointFactory) -> None:
    detector: ObjectDetector = DetectorLoader.load(
        coco_settings(checkpoint_factory(DetrFamily.RT_DETR, "contiguous_coco_darknet_names"), DetrFamily.RT_DETR)
    )
    pixels: UInt8Array = np.random.default_rng(0).integers(0, 256, (60, 80, 4), dtype=np.uint8)
    pixels[..., 3] = np.where(pixels[..., 3] < 128, 0, 255)
    on_white: UInt8Array = np.where(pixels[..., 3:] == 0, 255, pixels[..., :3]).astype(np.uint8)
    expected: DetectionResult = detector.detect(Image.fromarray(on_white))
    assert_same_detections([detector.detect(Image.fromarray(pixels))], [expected])
    with pytest.raises(ValueError, match="high-bit-depth"):
        detector.detect(Image.fromarray(np.zeros((8, 8), dtype=np.uint16)))


def test_mini_batches_stream_as_batches(checkpoint_factory: CheckpointFactory) -> None:
    settings: DetectorSettings = coco_settings(
        checkpoint_factory(DetrFamily.D_FINE, coco_labels_of(DetrFamily.D_FINE)), DetrFamily.D_FINE
    )
    detector: ObjectDetector = DetectorLoader.load(
        dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, batch_size=2))
    )
    expected: DetectionBatch = detector.detect_images(images())
    batches: list[DetectionBatch] = list(detector.iter_detect_batches(iter(images())))
    assert [len(batch) for batch in batches] == [2, 1]
    joined: DetectionBatch = DetectionBatch.concatenate(batches)
    np.testing.assert_array_equal(joined.row_groups.offsets, expected.row_groups.offsets)
    np.testing.assert_array_equal(joined.boxes.value, expected.boxes.value)
    assert_same_detections(joined, list(detector.detect_images(images())))


def test_class_filter_of_settings_and_of_a_call(checkpoint_factory: CheckpointFactory) -> None:
    directory: Path = checkpoint_factory(DetrFamily.RF_DETR, "category_id_coco_placeholders")
    settings: DetectorSettings = dataclasses.replace(
        coco_settings(directory, DetrFamily.RF_DETR),
        post_processing=dataclasses.replace(EVERY_CLASS, class_names=("person",)),
    )
    detector: ObjectDetector = DetectorLoader.load(settings)
    people: DetectionResult = detector.detect(images()[0])
    assert set(people.class_names) == {"person"}
    assert set(people.category_ids.tolist()) == {1}
    cars: DetectionResult = detector.detect(images()[0], dataclasses.replace(EVERY_CLASS, class_names=("car",)))
    assert set(cars.class_names) == {"car"}
    with pytest.raises(KeyError, match="unicorn"):
        detector.detect(images()[0], PostProcessing(class_names=("unicorn",)))


def test_unknown_class_in_settings_fails_when_built(checkpoint_factory: CheckpointFactory) -> None:
    directory: Path = checkpoint_factory(DetrFamily.RT_DETR, "contiguous_coco_darknet_names")
    settings: DetectorSettings = dataclasses.replace(
        coco_settings(directory, DetrFamily.RT_DETR), post_processing=PostProcessing(class_names=("unicorn",))
    )
    with pytest.raises(KeyError, match="unicorn"):
        DetectorLoader.load(settings)


def test_checkpoints_of_one_dataset_report_comparable_classes(checkpoint_factory: CheckpointFactory) -> None:
    contiguous: DetectionResult = DetectorLoader.load(
        coco_settings(checkpoint_factory(DetrFamily.D_FINE, "contiguous_coco_darknet_names"), DetrFamily.D_FINE)
    ).detect(images()[0])
    by_category_id: DetectionResult = DetectorLoader.load(
        coco_settings(checkpoint_factory(DetrFamily.LW_DETR, "category_id_coco_reserved_names"), DetrFamily.LW_DETR)
    ).detect(images()[0])
    for result in (contiguous, by_category_id):
        assert result.class_set == Coco80Class
        np.testing.assert_array_equal(result.category_ids, result.class_set.category_ids()[result.class_indices])


def test_objects365_checkpoints_map_both_numberings(checkpoint_factory: CheckpointFactory) -> None:
    for family, labels in (
        (DetrFamily.D_FINE, "category_id_objects365_leading_none"),
        (DetrFamily.LW_DETR, "contiguous_objects365_trailing_na"),
    ):
        settings: DetectorSettings = dataclasses.replace(
            coco_settings(checkpoint_factory(family, labels), family), dataset_class_set=DatasetClassSet.OBJECTS365
        )
        detector: ObjectDetector = DetectorLoader.load(settings)
        assert detector.detect(images()[0]).class_set == Objects365Class


def test_custom_checkpoints_use_their_own_labels(checkpoint_factory: CheckpointFactory, tmp_path: Path) -> None:
    torch.manual_seed(0)
    build_model(DetrFamily.RT_DETR, {0: "helmet", 1: "vest"}).save_pretrained(tmp_path)
    save_processor(DetrFamily.RT_DETR, tmp_path)
    settings: DetectorSettings = DetectorSettings(
        backend=DetectorBackend.DETR,
        parameters={"family": DetrFamily.RT_DETR.value},
        weights=WeightsSettings(name=str(tmp_path)),
        post_processing=EVERY_CLASS,
        execution=RuntimeSettings(device=Device.CPU),
    )
    result: DetectionResult = DetectorLoader.load(settings).detect(images()[0])
    assert result.class_set == CustomClasses((CustomClass(0, "helmet"), CustomClass(1, "vest")))
    assert set(result.class_names) <= {"helmet", "vest"}
    with pytest.raises(ValueError, match="match the classes of coco80 neither"):
        DetectorLoader.load(dataclasses.replace(settings, dataset_class_set=DatasetClassSet.COCO80))


def test_checkpoint_of_another_family_is_rejected(checkpoint_factory: CheckpointFactory) -> None:
    directory: Path = checkpoint_factory(DetrFamily.DETR, "category_id_coco_placeholders")
    with pytest.raises(ValueError, match="model_type 'detr', which is not of the family yolos"):
        DetectorLoader.load(coco_settings(directory, DetrFamily.YOLOS))


def test_checkpoint_without_focal_loss_is_rejected(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model: PreTrainedModel = build_model(DetrFamily.RT_DETR, load_id2label("contiguous_coco_darknet_names"))
    model.config.use_focal_loss = False
    model.save_pretrained(tmp_path)
    save_processor(DetrFamily.RT_DETR, tmp_path)
    with pytest.raises(ValueError, match="focal loss"):
        DetectorLoader.load(coco_settings(tmp_path, DetrFamily.RT_DETR))


def test_pickled_weights_need_permission(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model: PreTrainedModel = build_model(DetrFamily.DETR, load_id2label("category_id_coco_placeholders"))
    torch.save(model.state_dict(), tmp_path / "pytorch_model.bin")
    model.config.save_pretrained(tmp_path)
    save_processor(DetrFamily.DETR, tmp_path)
    assert not (tmp_path / "model.safetensors").exists()
    settings: DetectorSettings = coco_settings(tmp_path, DetrFamily.DETR)
    with pytest.raises(OSError, match="safetensors"):
        DetectorLoader.load(settings)
    allowed: DetectorSettings = dataclasses.replace(
        settings, weights=dataclasses.replace(settings.weights, is_pickle_allowed=True)
    )
    assert len(DetectorLoader.load(allowed).detect_images(images())) == len(images())


def test_configuration_without_labels_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "detr"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no id2label"):
        DetectorLoader.load(coco_settings(tmp_path, DetrFamily.DETR))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    with pytest.raises(ValueError, match="model_type 'llama'"):
        DetectorLoader.load(coco_settings(tmp_path, DetrFamily.DETR))


def test_empty_input_is_rejected(checkpoint_factory: CheckpointFactory) -> None:
    detector: ObjectDetector = DetectorLoader.load(
        coco_settings(checkpoint_factory(DetrFamily.DETR, "category_id_coco_placeholders"), DetrFamily.DETR)
    )
    with pytest.raises(ValueError, match="at least one image"):
        detector.detect_images([])


def image_tensors() -> list[torch.Tensor]:
    return [torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).contiguous() for image in images()]


@pytest.mark.parametrize("family", [DetrFamily.D_FINE, DetrFamily.RF_DETR, DetrFamily.DETR, DetrFamily.YOLOS])
def test_tensor_detection_equals_detection_of_images(checkpoint_factory: CheckpointFactory, family: DetrFamily) -> None:
    detector: ObjectDetector = DetectorLoader.load(
        coco_settings(checkpoint_factory(family, coco_labels_of(family)), family)
    )
    tensors: PaddedDetectionTensors = detector.detect_tensors(image_tensors())
    assert len(tensors) == 3
    assert tensors.device == torch.device("cpu")
    assert [size.width for size in tensors.image_sizes] == [80, 40, 80]
    assert_same_detections(tensors.to_batch(), detector.detect_images(images()))


def test_tensor_detection_of_a_batch_tensor(checkpoint_factory: CheckpointFactory) -> None:
    detector: ObjectDetector = DetectorLoader.load(
        coco_settings(checkpoint_factory(DetrFamily.RT_DETR, "contiguous_coco_darknet_names"), DetrFamily.RT_DETR)
    )
    same_size: list[torch.Tensor] = [image_tensors()[0], image_tensors()[2]]
    tensors: PaddedDetectionTensors = detector.detect_tensors(torch.stack(same_size), EVERY_CLASS)
    expected: DetectionBatch = detector.detect_images([images()[0], images()[2]], EVERY_CLASS)
    assert_same_detections(tensors.to_batch(), expected)
    assert tensors.pack(tensors.valid_rows()).row_groups.counts.tolist() == [len(result) for result in expected]


def test_invalid_image_tensors_are_rejected(checkpoint_factory: CheckpointFactory) -> None:
    detector: ObjectDetector = DetectorLoader.load(
        coco_settings(checkpoint_factory(DetrFamily.DETR, "category_id_coco_placeholders"), DetrFamily.DETR)
    )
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
    directory: Path = checkpoint_factory(DetrFamily.D_FINE, "contiguous_coco_darknet_names")
    detector: ObjectDetector = DetectorLoader.load(
        dataclasses.replace(
            coco_settings(directory, DetrFamily.D_FINE),
            execution=dataclasses.replace(coco_settings(directory, DetrFamily.D_FINE).execution, device=Device.CUDA),
        )
    )
    tensors: PaddedDetectionTensors = detector.detect_tensors([image.cuda() for image in image_tensors()])
    assert tensors.device.type == "cuda"
    assert tensors.pack(tensors.valid_rows()).roi_boxes().device.type == "cuda"
    reference: DetectionBatch = DetectorLoader.load(coco_settings(directory, DetrFamily.D_FINE)).detect_images(images())
    assert_same_detections(tensors.to_batch(), reference)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_images_are_detected_on_mps(checkpoint_factory: CheckpointFactory) -> None:
    settings: DetectorSettings = coco_settings(
        checkpoint_factory(DetrFamily.DETR, "category_id_coco_placeholders"), DetrFamily.DETR
    )
    detector: ObjectDetector = DetectorLoader.load(
        dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, device=Device.MPS))
    )
    assert detector.detect_tensors(image_tensors()).device.type == "mps"
    results: DetectionBatch = detector.detect_images(images())
    assert [size.width for size in results.image_sizes] == [80, 40, 80]
    assert_same_detections(results, DetectorLoader.load(settings).detect_images(images()))
