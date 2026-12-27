# object_detection

## Overview

A detector interface that does not depend on the model: settings choose a backend and its weights, the detector takes images, and the results name classes the same way whatever ran. Everything about one backend is under `backends/`; `runtimes/` holds what several of them share to run a model file, and the rest is used by every backend.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `ObjectDetector`, the loaded detector callers use, whatever its backend. |
| [settings.py](./settings.py) | `DetectorSettings`, the `detector` section of a configuration: backend, its parameters, weights and runtime. |
| [post_processing.py](./post_processing.py) | `PostProcessing`, which scored boxes become detections: threshold, number and classes. |
| [presets.py](./presets.py) | `DETECTOR_PRESETS`, which loads the YAML presets by name. |
| [weights.py](./weights.py) | `DETECTION_WEIGHTS`, the catalog of downloadable weights of every backend. |
| [config.py](./config.py) | `DetectionConfig`, a whole configuration file: detector, weights downloader and drawing. |
| [backends/](./backends/README.md) | The implementations, one folder per backend. |
| [export/](./export/README.md) | `DetectorExporter`, which exports a checkpoint to ONNX for ONNX Runtime or a Triton server. |
| [runtimes/](./runtimes/README.md) | What several backends share to run a published model file, by runtime. |
| [config/](./config/README.md) | The YAML presets, by backend. |
| [classes/](./classes/README.md) | The classes detectors report: those of public datasets, and custom ones. |
| [result/](./result/README.md) | Detections, as NumPy arrays or as torch tensors on the device. |
| [visualization/](./visualization/README.md) | Drawing of detections on images. |
| [cli/](./cli/README.md) | The `object-detect` command. |

## Examples

```python
detector = DETECTOR_PRESETS.load("detr/d_fine/small_coco").build()

result = detector.detect(image)
batch = detector.detect_images(images, PostProcessing(class_names=("person", "bicycle")))
on_device = detector.detect_tensors(image_tensors)
```
