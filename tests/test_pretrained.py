import dataclasses
import io
import urllib.request

import pytest
from PIL import Image

from object_detection import DetectionResult, DetectorBackend, Device, ObjectDetector, PostProcessing, PresetCatalog

# Two cats on a couch with two remotes, from the COCO 2017 validation set.
IMAGE_URL: str = "http://images.cocodataset.org/val2017/000000039769.jpg"
PRESETS: list[tuple[DetectorBackend, str]] = [
    (DetectorBackend.D_FINE, "nano_coco"),
    (DetectorBackend.RT_DETR, "r18vd"),
    (DetectorBackend.RF_DETR, "nano"),
    (DetectorBackend.LW_DETR, "tiny_coco"),
    (DetectorBackend.YOLOS, "tiny"),
]


@pytest.fixture(scope="module")
def cats() -> Image.Image:
    with urllib.request.urlopen(IMAGE_URL, timeout=60) as response:
        return Image.open(io.BytesIO(response.read())).convert("RGB")


@pytest.mark.pretrained
@pytest.mark.parametrize(("backend", "name"), PRESETS, ids=[f"{backend}/{name}" for backend, name in PRESETS])
def test_real_checkpoints_find_the_cats_in_one_category(cats: Image.Image, backend: DetectorBackend, name: str) -> None:
    detector: ObjectDetector = dataclasses.replace(PresetCatalog.load(backend, name), device=Device.CPU).build()
    result: DetectionResult = detector.detect(cats)
    cat_ids: list[int] = result.filter_by_class_names(["cat"]).category_ids.tolist()
    assert len(cat_ids) >= 2
    assert set(cat_ids) == {17}
    people: DetectionResult = detector.detect(cats, PostProcessing(class_names=("person",)))
    assert len(people) == 0
