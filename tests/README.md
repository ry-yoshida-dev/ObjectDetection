# tests

## Overview

Unit tests on tiny random checkpoints built locally, so no weights are downloaded; catalog downloads are replaced by a local snapshot folder or refused offline. Tests marked `pretrained` run real checkpoints from the Hub and are skipped unless `pytest --run-pretrained` is given.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | The `--run-pretrained` option and shared fixtures, among them `isolated_login`, which hides every real Hub token. |
| [tiny_checkpoints.py](./tiny_checkpoints.py) | Tiny configurations and processors of every backend. |
| [data/](./data) | `id2label` of real checkpoints, one file per column layout. |
| [test_package_import.py](./test_package_import.py) | Import without loading `torch` or `transformers`. |
| [test_label_sets.py](./test_label_sets.py) | Canonical label sets. |
| [test_checkpoint_label_map.py](./test_checkpoint_label_map.py) | Mapping of real `id2label` layouts. |
| [test_configuration.py](./test_configuration.py) | Settings, options and every preset. |
| [test_detection_config.py](./test_detection_config.py) | Every preset through `DictConfigHandler`, and Hydra composition with overrides into `DetectionConfig` (the model downloader with its Hub settings and use policy, the ONNX Runtime accelerator and provider options included, and an accelerator refused on another device), stopped before loading. |
| [test_detection_result.py](./test_detection_result.py) | Result types, in XYXY and XYWH. |
| [test_detection_batch.py](./test_detection_batch.py) | Packed host batches against the per-image results: views, selection, sorting, one-call suppression, empty images. |
| [test_detection_tensors.py](./test_detection_tensors.py) | Device-resident results, packing and the host transfer into batches. |
| [test_detection_weights.py](./test_detection_weights.py) | The pinned catalog weights, licensing and origin of every preset, and use policies on catalog, local and exported checkpoints. |
| [test_checkpoint_source.py](./test_checkpoint_source.py) | Where catalog, local and other Hub checkpoints load from, with the Hub settings of every call, without network access. |
| [test_query_decoder.py](./test_query_decoder.py) | Decoding, including equivalence with `transformers` post-processing and per-image suppression. |
| [test_rgb_conversion.py](./test_rgb_conversion.py) | Image input conversion. |
| [test_detector.py](./test_detector.py) | Loading and detecting with every backend, on images and on tensors (CUDA when available). |
| [test_export.py](./test_export.py) | ONNX and in-process Triton round trips. |
| [test_cli.py](./test_cli.py) | The command-line interface. |
| [test_visualization_style.py](./test_visualization_style.py) | Scaled lengths, label formats, styles and the former palette names. |
| [test_visualizer_config.py](./test_visualizer_config.py) | Style and visualizer configuration sections. |
| [test_detection_visualizer.py](./test_detection_visualizer.py) | Drawing results, including resolution independence and CJK labels. |
| [test_pretrained.py](./test_pretrained.py) | Real checkpoints on a COCO image (`--run-pretrained`). |
