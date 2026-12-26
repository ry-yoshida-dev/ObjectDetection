# result

## Overview

Result types shared by every backend, on the host as NumPy arrays. Boxes keep the format the detector produced, named by `boxes.box_format`; `xyxy` and `with_box_format` convert explicitly.

## Components

| Component | Description |
| --------- | ----------- |
| [detection_result.py](./detection_result.py) | `DetectionResult`, the detections of one image as arrays, with selection and filtering. |
| [detection.py](./detection.py) | `Detection`, one box with its confidence and `Category`. |
| [image_size.py](./image_size.py) | `ImageSize`, the width and height of a source image. |

## Examples

```python
cars = result.filter_by_class_names(["car", "truck"]).filter_by_confidence(0.6).sort_by_confidence()
xyxy, ids = cars.xyxy, cars.category_ids  # xyxy converts unless the boxes already hold corners
xywh = cars.with_box_format(Box2DFormat.XYWH)
```
