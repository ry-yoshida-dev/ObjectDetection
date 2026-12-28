# visualization

## Overview

Drawing of detection results through [ImageDrawing](https://github.com/ry-yoshida-dev/ImageDrawing): outlined boxes with labels on plates in the box color, sized as ratios of the image so they look alike at every resolution, and placed around the outlines clear of each other. Palettes and text colors are those of [Color](https://github.com/ry-yoshida-dev/Color) (`CategoricalPalette`, `TextColorChooser`). Imported on first access, since `image_drawing` loads OpenCV.

## Components

| Component | Description |
| --------- | ----------- |
| [visualizer.py](./visualizer.py) | `DetectionVisualizer`, drawing a `DetectionResult` on a PIL image, an RGB or BGR array, or an open `Canvas`. |
| [config.py](./config.py) | `VisualizerConfig`, the style and drawer as a configuration section. |
| [style/](./style/README.md) | `DetectionStyle` and its parts, the look of drawn detections. |

## Examples

```python
style = DetectionStyle(fill_opacity=0.18, font_path="NotoSansCJK-Bold.ttc")
drawing = DetectionVisualizer(style).draw(frame, result, channel_order=ChannelOrder.BGR)
```
