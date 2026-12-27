# preprocessing

## Overview

What images go through before a network, for the backends whose network does not come with an image processor of its own. Everything runs on the device of the images' input tensor.

## Components

| Component | Description |
| --------- | ----------- |
| [letterbox.py](./letterbox.py) | `Letterbox`, where an image lies in a fixed input, the drawing of a batch, and the way back for the boxes. |
| [normalization.py](./normalization.py) | `PixelNormalization`, the channel order, mean and standard deviation a network was trained on. |
