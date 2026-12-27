# checkpoint

## Overview

What `DetrDetector` and `DetectorExporter` read from the configuration of a `transformers` checkpoint before its weights: whether it is of the family the settings name, the model class that loads it, and which class each output column scores.

## Components

| Component | Description |
| --------- | ----------- |
| [config.py](./config.py) | `DetrCheckpointConfig`, the fields of `config.json` the detector needs. |
| [label_columns.py](./label_columns.py) | `DetrLabelColumns`, the class of every classifier column. |
| [placeholder_label.py](./placeholder_label.py) | `DetrPlaceholderLabel`, the labels of columns that stand for no class. |
