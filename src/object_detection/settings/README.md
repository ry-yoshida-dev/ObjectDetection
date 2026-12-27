# settings

## Overview

What decides which detector is loaded and what it reports, each a dataclass that a section of a YAML file builds.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `DetectorSettings`, the `detector` section: backend, its parameters, weights and runtime. |
| [post_processing.py](./post_processing.py) | `PostProcessing`, which scored boxes become detections: threshold, number and classes. |
| [presets.py](./presets.py) | `DETECTOR_PRESETS`, which loads the YAML presets of [config/](../config/README.md) by name. |
| [config_file.py](./config_file.py) | `DetectionConfig`, a whole configuration file: detector, weights downloader and drawing. |
