# style

## Overview

Frozen, validated settings of the look of drawn detections. `DetectionStyle` gathers them, and is built directly from the `visualizer.style` section of a configuration.

## Components

| Component | Description |
| --------- | ----------- |
| [appearance.py](./appearance.py) | `DetectionStyle`, everything about the look of drawn detections. |
| [color_mode.py](./color_mode.py) | `ColorMode`, coloring by class, by instance or with one color. |
| [label_format.py](./label_format.py) | `LabelFormat`, the class name and confidence parts of a label. |
| [draw_order.py](./draw_order.py) | `DrawOrder`, the order detections are drawn in. |
