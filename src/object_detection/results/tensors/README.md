# tensors

## Overview

Detections as torch tensors on the device that produced them, for a second stage on the same GPU such as a pose model on the crop of each person. `PaddedDetectionTensors` keeps a fixed number of ranked candidates per image, because dropping some would make the host wait to learn how many remain; `PackedDetectionTensors` keeps the detections only.

What makes the host wait for the device:

| Step | Waits |
| ---- | ----- |
| Detecting with `detr` in PyTorch | no |
| Detecting with `yolox` or `rtmdet` | once, for the number of boxes above the threshold; `yolox` once more, for its non-maximum suppression |
| Detecting with `ultralytics` | the library decides; it also copies the images to the host |
| `PaddedDetectionTensors.valid_rows`, `PackedDetectionTensors.rows_with_confidence`, `rows_of_classes`, `select_images` | once: the number of rows decides the shape |
| `PackedDetectionTensors.rows_after_suppression` | once: boxes are compared on the host |
| `to_batch`, of both | once: one copy of every field |
| `pack`, `concatenate`, `select` and `values[rows]` with known rows, `select_images` of `PaddedDetectionTensors` | no |

## Components

| Component | Description |
| --------- | ----------- |
| [padded.py](./padded.py) | `PaddedDetectionTensors`, the candidates of every image with a mask of the detections among them. |
| [packed.py](./packed.py) | `PackedDetectionTensors`, one row per detection. |

## Examples

```python
candidates = detector.detect_tensors(frames)  # (B, 3, H, W) uint8 on the GPU
people = candidates.pack(candidates.valid_rows())
crops = torchvision.ops.roi_align(frames.float(), people.roi_boxes(), output_size=(256, 192), aligned=True)
batch = candidates.to_batch()  # DetectionBatch; batch[i] is the DetectionResult of image i
```
