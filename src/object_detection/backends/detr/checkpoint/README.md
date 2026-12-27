# checkpoint

## Overview

Reading of `transformers` checkpoints for `DetrDetector` and `DetrExporter`: where they load from, whether they are of the family the settings name, and which class each output column scores.

## Components

| Component | Description |
| --------- | ----------- |
| [source.py](./source.py) | `DetrCheckpointSource`, where a checkpoint loads from once its intended use is checked. |
| [config.py](./config.py) | `DetrCheckpointConfig`, the fields of `config.json` the detector needs. |
| [label_columns.py](./label_columns.py) | `DetrLabelColumns`, the class of every classifier column. |
| [placeholder_label.py](./placeholder_label.py) | `DetrPlaceholderLabel`, the labels of columns that stand for no class. |
