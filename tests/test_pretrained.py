import dataclasses
import io
import urllib.request
from importlib.util import find_spec

import pytest
from _pytest.mark import ParameterSet
from inference_engine import Device
from PIL import Image

from object_detection import DETECTOR_PRESETS, DetectionResult, DetectorLoader, ObjectDetector, PostProcessing

# Two cats on a couch with two remotes, from the COCO 2017 validation set.
IMAGE_URL: str = "http://images.cocodataset.org/val2017/000000039769.jpg"
PRESETS: list[str | ParameterSet] = [
    "detr/d_fine/nano_coco",
    "detr/rt_detr/r18vd",
    "detr/rf_detr/nano",
    "detr/lw_detr/tiny_coco",
    "detr/yolos/tiny",
    "yolox/nano_coco",
    pytest.param(
        "ultralytics/yolo26n_coco",
        marks=pytest.mark.skipif(find_spec("ultralytics") is None, reason="needs the extra ultralytics"),
    ),
]


@pytest.fixture(scope="module")
def cats() -> Image.Image:
    with urllib.request.urlopen(IMAGE_URL, timeout=60) as response:
        return Image.open(io.BytesIO(response.read())).convert("RGB")


@pytest.mark.pretrained
@pytest.mark.parametrize("name", PRESETS)
def test_real_checkpoints_find_the_cats_as_one_class(cats: Image.Image, name: str) -> None:
    detector: ObjectDetector = DetectorLoader.load(
        dataclasses.replace(
            DETECTOR_PRESETS.load(name),
            execution=dataclasses.replace(DETECTOR_PRESETS.load(name).execution, device=Device.CPU),
        )
    )
    result: DetectionResult = detector.detect(cats)
    cat_ids: list[int] = result.select(result.rows_of_classes(["cat"])).category_ids.tolist()
    assert len(cat_ids) >= 2
    assert set(cat_ids) == {17}
    people: DetectionResult = detector.detect(cats, PostProcessing(class_names=("person",)))
    assert len(people) == 0
