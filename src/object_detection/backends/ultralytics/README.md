# ultralytics

## Overview

Runs YOLO26, YOLO11 and the other detection models of the [Ultralytics](https://github.com/ultralytics/ultralytics) library through its public API.

**The library and its weights are under AGPL-3.0**, or a paid license of Ultralytics. They are used only when this backend is built with the extra installed (`uv pip install "object-detection[ultralytics]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/`); everything else, reading these presets included, works without it. No code of the library is copied here.

| `weights.name` | `runtime` | |
| -------------- | --------- | - |
| `yolo26n`, ... of the catalog | `onnx` | The `.onnx` files Ultralytics publishes. |
| an `.onnx` file | `onnx` | An export of the library. |
| a `.pt` file | `pytorch` | A checkpoint of the library, also with `precision: float16`. It is a pickle, which the library opens with its allowlist of classes. The published ones are not in the catalog, because `ModelDownloader` refuses pickles of model objects. |

What to know when running it:

- By itself the library downloads files, installs packages, sends usage data and rewrites its settings file in the user's home. All of it is off here, unless the program imported the library before: then only the usage data is turned off.
- The library chooses the ONNX Runtime provider by `device`, so `onnx_runtime` cannot be set. It prepares images on the host, so `detect_tensors` copies them there; the detections stay on the device.
- Every image is letterboxed to the whole input size, so its detections do not depend on the rest of the batch. The library by itself runs `.pt` files on smaller, rectangular inputs, which changes boxes and confidences slightly.
- An `.onnx` file exported for a fixed size only runs at that size, so other `input_width` and `input_height` are refused.
- On the CPU, it changes the number of threads PyTorch uses in the whole program.
- It installs `opencv-python` next to the `opencv-contrib-python` of this package. Both write the same `cv2` folder: which of them is imported depends on the order of installation, and uninstalling either breaks `cv2` until the other is reinstalled. This package runs with either, but the image hashes of image-container need the contrib one.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `UltralyticsParameters`: input size and non-maximum suppression. |
| [detector.py](./detector.py) | `UltralyticsDetector`. |
| [importer.py](./importer.py) | `UltralyticsImporter`, the import of the library with its side effects off. |
| [weights.py](./weights.py) | The published weights with their source, digests, license and training data. |

## Examples

```python
settings = DetectorSettings(
    backend=DetectorBackend.ULTRALYTICS,
    parameters={"input_width": 1280, "input_height": 736},
    weights=WeightsSettings(name="runs/detect/train/weights/best.pt", license=License.AGPL_3_0_ONLY),
    execution=RuntimeSettings(device=Device.CUDA),
)
detector = DetectorLoader.load(settings)  # reports the classes the checkpoint names
```
