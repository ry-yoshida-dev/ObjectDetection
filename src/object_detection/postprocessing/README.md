# postprocessing

## Overview

What the boxes of a network go through before they are detections, for the backends whose network or library does not do it.

## Components

| Component | Description |
| --------- | ----------- |
| [selection.py](./selection.py) | `DetectionSelection`: confidence threshold, wanted classes, non-maximum suppression, the best of each image, and clipping to it. |
