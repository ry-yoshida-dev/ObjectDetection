# visualization

## Overview

Drawing of detection results through [ImageDrawing](https://github.com/ry-yoshida-dev/ImageDrawing): outlined boxes with labels on plates in the box color, sized as ratios of the image so they look alike at every resolution. Imported on first access, since `image_drawing` loads OpenCV.

## Components

| Component | Description |
| --------- | ----------- |
| [visualizer.py](./visualizer.py) | `DetectionVisualizer`, drawing a `DetectionResult` on a PIL image, an RGB or BGR array, or an open `Canvas`. |
| [style.py](./style.py) | `DetectionStyle`, the frozen appearance with the presets `filled`, `bold`, `minimal` and `per_box`. |
| [scaled_length.py](./scaled_length.py) | `ScaledLength`, a pixel size as a ratio of a reference length, clamped to a pixel range. |
| [reference_length.py](./reference_length.py) | `ReferenceLength`, the image or per-box length sizes are proportional to. |
| [color_mode.py](./color_mode.py) | `ColorMode`, coloring by class, by instance or with one color. |
| [color_palette.py](./color_palette.py) | `ColorPalette`, colors assigned to class indices or track ids, with the `vivid` and `colorblind_safe` presets. |
| [contrast_text_color.py](./contrast_text_color.py) | `ContrastTextColor`, dark or light label text chosen by plate luminance. |
| [label_format.py](./label_format.py) | `LabelFormat`, the track id, class name and confidence parts of a label. |
| [draw_order.py](./draw_order.py) | `DrawOrder`, the order detections are drawn in. |

## Examples

```python
style = DetectionStyle.filled().with_font(Path("NotoSansCJK-Bold.ttc"))
drawing = DetectionVisualizer(style).draw(frame, result, track_ids=track_ids, channel_order=ChannelOrder.BGR)
```
