# tests

## Overview

Unit tests on tiny random checkpoints built locally, so no weights are downloaded; catalog downloads are replaced by a local snapshot folder or refused offline. The other backends run on scripted model outputs and a stand-in for the Ultralytics library. Tests marked `pretrained` run real weights and are skipped unless `pytest --run-pretrained` is given.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | The `--run-pretrained` option and shared fixtures, among them `isolated_login`, which hides every real Hub token. |
| [tiny_checkpoints.py](./tiny_checkpoints.py) | Tiny configurations and processors of every `DetrFamily`. |
| [scripted_models.py](./scripted_models.py) | ONNX files, in memory or in a file, that return given outputs. |
| [data/](./data) | `id2label` of real checkpoints, one file per numbering of columns, and the label tables of 0.2.1, which the class enums must equal. |
| [test_package_import.py](./test_package_import.py) | Import without loading `torch` or `transformers`. |
| [test_class_sets.py](./test_class_sets.py) | Class enums, the two COCO numberings and lookup by name, against the published label tables. |
| [test_detr_label_columns.py](./test_detr_label_columns.py) | The class of every column of real `id2label`s. |
| [test_settings.py](./test_settings.py) | Settings, the parameters of the backends and every preset. |
| [test_config.py](./test_config.py) | Every preset through `DictConfigHandler`, and Hydra composition with overrides into `DetectionConfig`. |
| [test_single_image.py](./test_single_image.py) | Result types, in XYXY and XYWH. |
| [test_batch.py](./test_batch.py) | Packed batches against the results of each image: selection, sorting, suppression, empty images. |
| [test_tensors.py](./test_tensors.py) | Device-resident results, packing and the host transfer into batches. |
| [test_weights.py](./test_weights.py) | The pinned catalog weights, licensing and origin of every preset, and use policies on catalog, local and exported checkpoints. |
| [test_detr_checkpoint.py](./test_detr_checkpoint.py) | Where the detector and exporter load catalog, local and other Hub checkpoints from, without network access, and the model class of every family. |
| [test_detr_query_decoder.py](./test_detr_query_decoder.py) | Decoding, including equivalence with `transformers` post-processing. |
| [test_row_aligned_data.py](./test_row_aligned_data.py) | Embeddings and keypoints following detections through every operation, in both forms. |
| [test_detector.py](./test_detector.py) | Loading and detecting with every family, on images and on tensors (CUDA and MPS when available). |
| [test_detr_export.py](./test_detr_export.py) | ONNX and in-process Triton round trips. |
| [test_fixed_input_parameters.py](./test_fixed_input_parameters.py) | The settings and classes `yolox` and `rtmdet` share. |
| [test_box_restorer.py](./test_box_restorer.py) | Boxes mapped from resized images back to the images. |
| [test_selector.py](./test_selector.py) | Suppression across images and classes, and boxes outside the image. |
| [test_yolox.py](./test_yolox.py) | Decoding and suppression against a scalar reference, resizing, ONNX Runtime and in-process Triton. |
| [test_yolox_checkpoint.py](./test_yolox_checkpoint.py) | Checkpoints of every YOLOX architecture in PyTorch, and against their ONNX export. |
| [test_rtmdet.py](./test_rtmdet.py) | Mapping of boxes back to the images, normalization and the person classes. |
| [test_ultralytics.py](./test_ultralytics.py) | What the library is asked for, its import with side effects off, and everything that works without it. |
| [test_cli.py](./test_cli.py) | The command-line interface. |
| [test_style.py](./test_style.py) | Scaled lengths, label formats and styles. |
| [test_visualizer_config.py](./test_visualizer_config.py) | Style and visualizer configuration sections. |
| [test_visualizer.py](./test_visualizer.py) | Drawing results, including resolution independence and CJK labels. |
| [test_pretrained.py](./test_pretrained.py) | Real checkpoints on a COCO image (`--run-pretrained`). |
