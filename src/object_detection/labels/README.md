# labels

## Overview

The classes a detector reports. Those of public datasets are enums of [ObjectDetectionFormat](https://github.com/ry-yoshida-dev/ObjectDetectionFormat) whose values are the class indices detections carry, so code writes `Coco80Class.PERSON` instead of a number or a string. A model trained on other data brings its own `CustomClasses`. Detections hold either as their `LabelSet`; both give names and dataset ids and find classes by name.

A detector trained on people only reports `PersonClass`, whose one member is `PERSON`.

COCO numbers its classes in two ways, and confusing them is the usual mistake:

| Enum | Numbers | Stop sign | Used by |
| ---- | ------- | --------: | ------- |
| `Coco80Class` | 0 to 79, no gaps | 11 | `class_indices` of detections |
| `Coco90Class` | 1 to 90, ten of them unused | 13 | `category_ids` of detections, COCO annotation and result files |

The same class has the same member name in both, and `Coco80Class.STOP_SIGN.coco90` converts.

## Components

| Component | Description |
| --------- | ----------- |
| [dataset.py](./dataset.py) | `DatasetLabelSet`, the public datasets the settings choose from, each with its enum. |
| [custom_classes.py](./custom_classes.py) | `CustomClasses`, the classes of a model trained on its own dataset. |
| [custom_class.py](./custom_class.py) | `CustomClass`, one of those: category id, label and aliases. |

## Examples

```python
people = batch.select(np.flatnonzero(batch.class_indices == Coco80Class.PERSON))
stop_signs = batch.select(np.flatnonzero(batch.category_ids == Coco90Class.STOP_SIGN))  # the dataset's own number
Coco80Class.indices_of(["person", "motorbike"])  # [0, 3]
```
