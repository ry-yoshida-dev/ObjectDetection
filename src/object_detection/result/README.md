# result

## Overview

Result types shared by every backend, on the host as NumPy arrays: `DetectionBatch` holds the detections of many images packed into one array per field, so filtering, sorting, suppression and crops run once over the batch, and is also the sequence of each image's `DetectionResult`. Boxes keep the format the detector produced, named by `boxes.box_format`; `xyxy` and `with_box_format` convert explicitly.

## Components

| Component | Description |
| --------- | ----------- |
| [detection_batch.py](./detection_batch.py) | `DetectionBatch`, the detections of many images in packed arrays with the row offsets of each image. |
| [detection_result.py](./detection_result.py) | `DetectionResult`, the detections of one image as arrays, with selection and filtering. |
| [detection.py](./detection.py) | `Detection`, one box with its confidence and `Category`. |
| [image_size.py](./image_size.py) | `ImageSize`, the width and height of a source image. |

## Examples

```python
cars = result.filter_by_class_names(["car", "truck"]).filter_by_confidence(0.6).sort_by_confidence()
xyxy, ids = cars.xyxy, cars.category_ids  # xyxy converts unless the boxes already hold corners
xywh = cars.with_box_format(Box2DFormat.XYWH)

people = batch.filter_by_class_names(["person"]).suppress(0.6)  # one call for every image
crops = people.roi_boxes()  # (N, 5): image index, x1, y1, x2, y2
first_image = people[0]  # DetectionResult viewing the packed arrays
```
