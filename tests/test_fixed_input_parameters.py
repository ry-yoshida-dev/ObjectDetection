from collections.abc import Mapping

import pytest
from inference_engine import RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings
from object_detection_format import Coco80Class

from object_detection import CustomClasses, DatasetClassSet, DetectorBackend, DetectorLoader, DetectorSettings
from object_detection.backends.fixed_input_parameters import FixedInputParameters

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
    FixedInputParameters.from_settings(settings(backend, {"triton_model_name": "detector"}, runtime=RuntimeKind.TRITON))


def test_classes_come_from_the_dataset_or_the_parameters() -> None:
    of_dataset: DetectorSettings = settings(DetectorBackend.RTMDET, {})
    own: DetectorSettings = settings(
        DetectorBackend.RTMDET, {"class_names": ["helmet", "vest"]}, dataset_class_set=None
    )
    assert FixedInputParameters.from_settings(of_dataset).class_set(of_dataset) == Coco80Class
    classes: object = FixedInputParameters.from_settings(own).class_set(own)
    assert isinstance(classes, CustomClasses)
    assert classes.labels() == ("helmet", "vest")
    assert classes.category_ids().tolist() == [0, 1]
