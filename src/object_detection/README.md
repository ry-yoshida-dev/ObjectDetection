# object_detection

## Overview

A detector interface that does not depend on the model: settings choose a backend and its weights, `DetectorLoader` loads the detector, the detector takes images, and the results name classes the same way whatever ran. Everything about one backend is under `backends/`; the rest is used by every backend.

## Components

| Component | Description |
| --------- | ----------- |
| [settings/](./settings/README.md) | What a caller starts from: the settings of a detector and the packaged presets. |
| [backends/](./backends/README.md) | `ObjectDetector`, the loaded detector callers use, its implementations, and their downloadable weights. |
| [preprocessing/](./preprocessing/README.md) | Resizing and normalization of images for networks without an image processor of their own. |
| [postprocessing/](./postprocessing/README.md) | The choice of detections among the boxes such a network predicts. |
| [export/](./export/README.md) | `DetectorExporter`, which exports a checkpoint to ONNX for ONNX Runtime or a Triton server. |
| [config/](./config/README.md) | The YAML presets, by backend. |
| [classes/](./classes/README.md) | The classes detectors report: those of public datasets, and custom ones. |
| [results/](./results/README.md) | Detections, as NumPy arrays or as torch tensors on the device. |
| [visualization/](./visualization/README.md) | Drawing of detections on images. |
| [cli/](./cli/README.md) | The `object-detect` command. |

## Examples

```python
detector = DetectorLoader.load(DETECTOR_PRESETS.load("detr/d_fine/small_coco"))

result = detector.detect(image)
batch = detector.detect_images(images, PostProcessing(class_names=("person", "bicycle")))
on_device = detector.detect_tensors(image_tensors)
```
