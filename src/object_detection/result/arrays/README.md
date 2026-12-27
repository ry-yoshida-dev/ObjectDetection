# arrays

## Overview

Detections as NumPy arrays on the host, for applications that filter, draw, count or save them.

## Components

| Component | Description |
| --------- | ----------- |
| [batch.py](./batch.py) | `DetectionBatch`, the detections of many images in one array per field; also the sequence of each image's result. |
| [single_image.py](./single_image.py) | `DetectionResult`, the detections of one image. |

## Examples

```python
people = batch.select(batch.rows_of_classes(["person"]))
people = people.select(people.rows_after_suppression(0.6))  # one call for every image
crops = people.roi_boxes()  # (N, 5): image index, x1, y1, x2, y2
first_image = people[0]
xywh = first_image.with_box_format(Box2DFormat.XYWH)
```
