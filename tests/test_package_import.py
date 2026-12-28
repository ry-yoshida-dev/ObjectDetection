import subprocess
import sys

HEAVY_MODULES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "transformers",
    "huggingface_hub",
    "cv2",
    "inference_engine",
    "image_container",
    "image_drawing",
    "ultralytics",
    "object_detection.backends.detr.detector",
    "object_detection.settings.detector",
)


def run(script: str) -> str:
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    return completed.stdout.strip()


def test_package_import_loads_no_model_library() -> None:
    script: str = (
        "import sys\n"
        + "import object_detection\n"
        + "object_detection.DatasetClassSet.COCO80.class_type.labels()\n"
        + f"print(','.join(name for name in {HEAVY_MODULES!r} if name in sys.modules))\n"
    )
    assert run(script) == ""


def test_a_detector_loads_the_models_of_its_family_only() -> None:
    script: str = (
        "import sys\n"
        + "import object_detection.backends.detr.detector\n"
        + "from object_detection.backends.detr import DetrFamily\n"
        + "DetrFamily.YOLOS.model_class\n"
        + "print([name for name in ('yolos', 'd_fine', 'rf_detr', 'dab_detr')\n"
        + "       if f'transformers.models.{name}.modeling_{name}' in sys.modules])\n"
    )
    assert run(script) == "['yolos']"


def test_lazy_names_resolve_on_access() -> None:
    script: str = (
        "import object_detection\n"
        + "print(object_detection.DetectorSettings.__name__, object_detection.DetectorLoader.__name__)\n"
    )
    assert run(script) == "DetectorSettings DetectorLoader"


def test_visualization_names_resolve_on_access() -> None:
    script: str = (
        "import object_detection\n"
        + "print(object_detection.DetectionVisualizer.__name__, object_detection.ColorMode.BY_CLASS.value)\n"
    )
    assert run(script) == "DetectionVisualizer by_class"


def test_names_the_package_lacks_are_missing_attributes() -> None:
    script: str = "import object_detection\nprint(hasattr(object_detection, 'Nothing'))\n"
    assert run(script) == "False"
