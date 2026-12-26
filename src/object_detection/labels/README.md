# labels

## Overview

Canonical dataset label sets, and the mapping from a checkpoint's output columns (`config.id2label`) onto one of them. A detection's class is a `Category` of a `LabelSet`: its contiguous index, the dataset's own category id and its name.

## Components

| Component | Description |
| --------- | ----------- |
| [category.py](./category.py) | `Category`, one class of a label set. |
| [category_row.py](./category_row.py) | `CategoryRow`, a `(category id, name, aliases)` table row. |
| [label_set.py](./label_set.py) | `LabelSet`, ordered categories with lookup by index, category id and name. |
| [dataset_label_set.py](./dataset_label_set.py) | `DatasetLabelSet`, the canonical label sets: COCO, Objects365 v2, PASCAL VOC. |
| [label_layout.py](./label_layout.py) | `LabelLayout`, whether output columns follow contiguous indices or category ids. |
| [checkpoint_label_map.py](./checkpoint_label_map.py) | `CheckpointLabelMap`, validated mapping of output columns to categories, placeholders excluded. |
| [tables/](./tables/README.md) | The category tables of the canonical label sets, with their sources. |

## Examples

```python
from object_detection import CheckpointLabelMap, DatasetLabelSet

label_map = CheckpointLabelMap.for_dataset(config.id2label, DatasetLabelSet.COCO.label_set)
person_columns = label_map.columns_of(label_map.label_set.indices_of(["person"]))
```
