# results

## Overview

What detectors return, in two forms: NumPy arrays on the host for applications, and torch tensors on the device for GPU pipelines. One detection is one row in both. Finding rows (`rows_with_confidence`, `rows_of_classes`, `rows_by_confidence`, `rows_after_suppression`) is separate from keeping them (`select`), so embeddings, keypoints or anything else with one row per detection follows by the same rows and needs no field here.

## Components

| Component | Description |
| --------- | ----------- |
| [array.py](./array.py) | `ArrayDetections`, the fields and operations all NumPy results share. |
| [arrays/](./arrays/README.md) | Detections as NumPy arrays, returned by `detect` and `detect_images`. |
| [tensor.py](./tensor.py) | `TensorDetections`, the fields all tensor results share. |
| [tensors/](./tensors/README.md) | Detections as torch tensors, returned by `detect_tensors`. |
| [detection.py](./detection.py) | `Detection`, one object, for code that handles objects one by one. |

## Examples

```python
rows = batch.rows_after_suppression(0.6)
batch, embeddings, keypoints = batch.select(rows), embeddings[rows], keypoints[rows]
```
