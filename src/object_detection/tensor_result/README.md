# tensor_result

## Overview

Detections kept as torch tensors on the device that produced them, returned by `ObjectDetector.detect_tensors` for GPU pipelines; `DetectionResult` on the host stays the default of `detect_images`. `DetectionTensors` keeps a fixed number of ranked rows per image with an `is_valid` mask, so post-processing never makes the host wait for the device; `PackedDetectionTensors` keeps only the detections, flattened with the image of each, in the layout of `torchvision.ops.roi_align`. Boxes carry their `Box2DFormat` and convert on the device with `BoxTensorConversion`, which computes what `geometry.Box2dConverter` does on NumPy arrays.

What makes the host wait for the device, and what does not:

| Step | Waits |
| ---- | ----- |
| Preprocessing, forward pass, ranking (top-K), thresholding, scaling, clipping, format conversion | no |
| Copy of image sizes to the device (16 bytes per image, reused for repeated sizes) | no device sync; the host copies from pageable memory |
| Non-maximum suppression (`nms_iou_threshold`), once per mini-batch | yes: the number of kept boxes is data-dependent |
| `DetectionTensors.packed()` | once: the number of detections decides the shape |
| `DetectionTensors.to_results()` | once: a single copy of every field to the host |
| `PackedDetectionTensors.counts()` | no (`torch.bincount` would) |
| ONNX Runtime and Triton graphs | their outputs come back on the CPU until `inference_engine` binds them to the device |

## Components

| Component | Description |
| --------- | ----------- |
| [detection_tensors.py](./detection_tensors.py) | `DetectionTensors`, fixed-shape detections of a batch with a validity mask. |
| [packed_detection_tensors.py](./packed_detection_tensors.py) | `PackedDetectionTensors`, one row per detection with its image index. |
| [box_tensor_conversion.py](./box_tensor_conversion.py) | `BoxTensorConversion`, box formats converted on the device. |

## Examples

```python
detections = detector.detect_tensors(frames)  # (B, 3, H, W) uint8 on the GPU
people = detections.packed()
crops = torchvision.ops.roi_align(frames.float(), people.roi_boxes(), output_size=(256, 192), aligned=True)
results = detections.to_results()
```
