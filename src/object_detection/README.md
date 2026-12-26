# object_detection

## Overview

Model-independent detector interface, settings and result types for closed-set object detection, the canonical dataset label sets, the YAML presets of every supported checkpoint, the backends implementing the interface, and the drawing of results.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `ObjectDetector`, the runtime-independent base with `detect`, `detect_images`, `iter_detect_images` and `detect_tensors`. |
| [settings.py](./settings.py) | `DetectorSettings`, everything needed to load and run a detector; `build(model_downloader)` loads it after checking the downloader's use policy, `export_onnx` and `export_triton` export it. |
| [detection_config.py](./detection_config.py) | `DetectionConfig`, the detector, model downloader (Hub settings), use policy and visualizer sections of one config (e.g. Hydra), built with `DictConfigHandler`. |
| [preset_catalog.py](./preset_catalog.py) | `PresetCatalog`, listing and loading the YAML presets into `DetectorSettings`, and the catalog weights of each. |
| [weights/](./weights/README.md) | `DETECTION_WEIGHTS`, the `ModelCatalog` of every preset checkpoint: pinned files, licensing and origin. |
| [options/](./options/README.md) | Options composing `DetectorSettings`. |
| [labels/](./labels/README.md) | Dataset label sets and the mapping of checkpoint output columns onto them. |
| [config/](./config/README.md) | YAML presets of every backend. |
| [result/](./result/README.md) | `DetectionBatch`, `DetectionResult`, `Detection`, `ImageSize`: results on the host as NumPy arrays. |
| [tensor_result/](./tensor_result/README.md) | `DetectionTensors`, `PackedDetectionTensors`: results kept on the device as torch tensors. |
| [images/](./images/README.md) | Accepted image inputs and their RGB conversion. |
| [backends/](./backends/README.md) | Concrete detectors, one sub-package per model family. |
| [exports/](./exports/README.md) | Export to ONNX files or a Triton model repository, and loading of exported detectors. |
| [cli/](./cli/README.md) | The `object-detect` command. |
| [visualization/](./visualization/README.md) | `DetectionVisualizer` and `DetectionStyle`, drawing results at any image resolution. |

## Examples

```python
detector = settings.build()

result = detector.detect(image)
batch = detector.detect_images(images, PostProcessing(class_names=("person", "bicycle")))
on_device = detector.detect_tensors(image_tensors)
```
