# postprocessing

## Overview

What the boxes of a network go through before they are detections, for the backends whose network or library does not do it.

## Components

| Component | Description |
| --------- | ----------- |
| [box_restorer.py](./box_restorer.py) | `BoxRestorer`, which maps boxes from the resized images back to the images. |
| [selector.py](./selector.py) | `DetectionSelector`: confidence threshold, wanted classes, non-maximum suppression, the best of each image, and clipping to it. |
