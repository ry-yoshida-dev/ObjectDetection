# visualization

## Overview

Drawing of detection results through [ImageDrawing](https://github.com/ry-yoshida-dev/ImageDrawing): outlined boxes with labels on plates in the box color, sized as ratios of the image so they look alike at every resolution, and placed around the outlines clear of each other. Palettes and text colors are those of [Color](https://github.com/ry-yoshida-dev/Color) (`CategoricalPalette`, `ReadableTextColor`; `ColorPalette` and `ContrastTextColor` remain as their aliases). Imported on first access, since `image_drawing` loads OpenCV.

## Components

| Component | Description |
| --------- | ----------- |
| [visualizer.py](./visualizer.py) | `DetectionVisualizer`, drawing a `DetectionResult` on a PIL image, an RGB or BGR array, or an open `Canvas`. |
| [style.py](./style.py) | `DetectionStyle`, the frozen appearance with the presets `filled`, `bold`, `minimal` and `per_box`. |
| [style_config.py](./style_config.py) | `DetectionStyleConfig`, the style as a configuration section, with the palette as a `color.CategoricalPalette` section and the other fields, colors as `Hex`, as in `DetectionStyle`. |
| [visualizer_config.py](./visualizer_config.py) | `VisualizerConfig`, the style and drawer as a configuration section. |
| [scaled_length.py](./scaled_length.py) | `ScaledLength`, a pixel size as a ratio of a reference length, clamped to a pixel range. |
| [reference_length.py](./reference_length.py) | `ReferenceLength`, the image or per-box length sizes are proportional to. |
| [color_mode.py](./color_mode.py) | `ColorMode`, coloring by class, by instance or with one color. |
| [label_format.py](./label_format.py) | `LabelFormat`, the track id, class name and confidence parts of a label. |
| [draw_order.py](./draw_order.py) | `DrawOrder`, the order detections are drawn in. |

## Examples

```python
style = DetectionStyle.filled().with_font(Path("NotoSansCJK-Bold.ttc"))
drawing = DetectionVisualizer(style).draw(frame, result, track_ids=track_ids, channel_order=ChannelOrder.BGR)
```
