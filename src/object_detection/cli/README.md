# cli

## Overview

The `object-detect` command: detect objects in image files and write one JSON file per image, stating the format of its boxes.

## Components

| Component | Description |
| --------- | ----------- |
| [command.py](./command.py) | `DetectCommand`, argument parsing and the detection loop. |
| [image_files.py](./image_files.py) | `ImageFiles`, collection of image paths from files and directories. |
| [image_file_stream.py](./image_file_stream.py) | `ImageFileStream`, lazy loading of the collected images. |

## Examples

```bash
object-detect --preset rt_detr/r50vd --confidence-threshold 0.4 --output-directory detections photo.jpg images/
```
