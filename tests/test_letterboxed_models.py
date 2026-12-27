from collections.abc import Mapping

import numpy as np
import pytest
import torch
from image_size import ImageSize
from inference_engine import RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings
from object_detection_format import Coco80Class
from PIL import Image

from object_detection import CustomClasses, DatasetClassSet, DetectorBackend, DetectorLoader, DetectorSettings
from object_detection.backends.model_parameters import ModelParameters
from object_detection.preprocessing import Letterbox, PixelNormalization

SIZE: dict[str, object | None] = {"input_width": 64, "input_height": 64}


def settings(
    backend: DetectorBackend,
    parameters: Mapping[str, object | None],
    *,
    runtime: RuntimeKind = RuntimeKind.ONNX,
    dataset_class_set: DatasetClassSet | None = DatasetClassSet.COCO80,
) -> DetectorSettings:
    return DetectorSettings(
        backend=backend,
        parameters={**SIZE, **parameters},
        weights=WeightsSettings(name="model.onnx"),
        dataset_class_set=dataset_class_set,
        execution=RuntimeSettings(runtime=runtime),
    )


@pytest.mark.parametrize("backend", [DetectorBackend.YOLOX, DetectorBackend.RTMDET])
def test_settings_must_suit_a_model(backend: DetectorBackend) -> None:
    with pytest.raises(ValueError, match="triton_model_name"):
        DetectorLoader.load(settings(backend, {}, runtime=RuntimeKind.TRITON))
    with pytest.raises(ValueError, match="either dataset_class_set or class_names"):
        DetectorLoader.load(settings(backend, {}, dataset_class_set=None))
    with pytest.raises(ValueError, match="either dataset_class_set or class_names"):
        DetectorLoader.load(settings(backend, {"class_names": ["helmet"]}))
    with pytest.raises(ValueError, match="input size must be positive"):
        DetectorLoader.load(settings(backend, {"input_width": 0}))
    with pytest.raises(ValueError, match="unique"):
        DetectorLoader.load(settings(backend, {"class_names": ["helmet", "Helmet"]}, dataset_class_set=None))
    ModelParameters.from_settings(settings(backend, {"triton_model_name": "detector"}, runtime=RuntimeKind.TRITON))


def test_classes_come_from_the_dataset_or_the_parameters() -> None:
    of_dataset: DetectorSettings = settings(DetectorBackend.RTMDET, {})
    own: DetectorSettings = settings(
        DetectorBackend.RTMDET, {"class_names": ["helmet", "vest"]}, dataset_class_set=None
    )
    assert ModelParameters.from_settings(of_dataset).class_set(of_dataset) == Coco80Class
    classes: object = ModelParameters.from_settings(own).class_set(own)
    assert isinstance(classes, CustomClasses)
    assert classes.labels() == ("helmet", "vest")
    assert classes.category_ids().tolist() == [0, 1]


def test_images_are_resized_as_bilinear_interpolation_between_pixel_centers() -> None:
    pixels: np.ndarray[tuple[int, ...], np.dtype[np.uint8]] = np.random.default_rng(5).integers(
        0, 256, (5, 7, 3), dtype=np.uint8
    )
    letterbox: Letterbox = Letterbox(width=11, height=4, scale_x=11 / 7, scale_y=4 / 5)
    stacked: torch.Tensor = Letterbox.stack(
        [Image.fromarray(pixels)], [letterbox], ImageSize(width=12, height=6), torch.device("cpu")
    )
    assert stacked.shape == (1, 3, 6, 12)
    for row in range(4):
        for column in range(11):
            y: float = min(max((row + 0.5) * 5 / 4 - 0.5, 0.0), 4.0)
            x: float = min(max((column + 0.5) * 7 / 11 - 0.5, 0.0), 6.0)
            top, left = min(int(y), 3), min(int(x), 5)
            corners: np.ndarray[tuple[int, ...], np.dtype[np.float64]] = pixels[top : top + 2, left : left + 2].astype(
                np.float64
            )
            above, below = corners[:, 0] * (1 - (x - left)) + corners[:, 1] * (x - left)
            expected: np.ndarray[tuple[int, ...], np.dtype[np.float64]] = above * (1 - (y - top)) + below * (y - top)
            np.testing.assert_allclose(stacked[0, :, row, column].numpy(), expected, atol=0.501)
    assert (stacked[:, :, 4:] == Letterbox.BORDER_VALUE).all()
    assert (stacked[:, :, :, 11:] == Letterbox.BORDER_VALUE).all()


def test_pixels_are_reordered_and_normalized() -> None:
    images: torch.Tensor = torch.tensor([10.0, 20.0, 30.0]).reshape(1, 3, 1, 1)
    normalized: torch.Tensor = PixelNormalization(
        is_bgr=True, mean=(1.0, 2.0, 3.0), standard_deviation=(2.0, 4.0, 7.0)
    ).apply(images)
    np.testing.assert_allclose(normalized.flatten().numpy(), [14.5, 4.5, 1.0])
    assert torch.equal(PixelNormalization(is_bgr=False).apply(images), images)
    with pytest.raises(ValueError, match="positive"):
        PixelNormalization(is_bgr=False, standard_deviation=(1.0, 0.0, 1.0))
