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
    "object_detection.backends.detr",
    "object_detection.settings",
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
        + "object_detection.DatasetLabelSet.COCO.label_set\n"
        + f"print(','.join(name for name in {HEAVY_MODULES!r} if name in sys.modules))\n"
    )
    assert run(script) == ""


def test_lazy_names_resolve_on_access() -> None:
    script: str = (
        "import object_detection\n"
        + "print(object_detection.DetectorSettings.__name__, object_detection.Device.CPU.value)\n"
    )
    assert run(script) == "DetectorSettings cpu"


def test_visualization_names_resolve_on_access() -> None:
    script: str = (
        "import object_detection\n"
        + "print(object_detection.DetectionVisualizer.__name__, object_detection.ColorMode.BY_CLASS.value)\n"
    )
    assert run(script) == "DetectionVisualizer by_class"
