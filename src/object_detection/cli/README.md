# cli

## Overview

The `object-detect` command, which detects objects in image files and writes one JSON file per image.

## Components

| Component | Description |
| --------- | ----------- |
| [command.py](./command.py) | `DetectCommand`, argument parsing and the detection loop. |

## Examples

```bash
object-detect --preset detr/rt_detr/r50vd --confidence-threshold 0.4 --output-directory detections photo.jpg images/
object-detect --weights checkpoints/helmets --backend detr --parameters family=rt_detr --output-directory detections images/
object-detect --weights helmets.onnx --backend yolox --runtime onnx --parameters input_width=640 input_height=640 "class_names=[helmet,vest]" --batch-size 1 --output-directory detections images/
```
