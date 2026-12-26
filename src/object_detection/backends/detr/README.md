# detr

## Overview

One detector for every DETR-style `transformers` checkpoint: a set of queries, each with class logits and a normalized CXCYWH box. The checkpoint's configuration is validated and its labels mapped before any weight is loaded, and the graph runs on any `inference_engine` runtime.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `DetrDetector`, loading a checkpoint and detecting through a graph runtime. |
| [checkpoint_source.py](./checkpoint_source.py) | `CheckpointSource`, a checkpoint whose use is checked, downloaded from the catalog or found locally or on the Hub, with the `from_pretrained` arguments loading it. |
| [checkpoint_config.py](./checkpoint_config.py) | `CheckpointConfig`, the validated parts of a checkpoint's `config.json`. |
| [class_scoring.py](./class_scoring.py) | `ClassScoring`, sigmoid top-K or softmax with a no-object column. |
| [query_decoder.py](./query_decoder.py) | `QueryDecoder`, from logits and boxes to `DetectionTensors` on the device, and to `DetectionResult`s. |
| [detection_graph.py](./detection_graph.py) | `DetectionGraph`, the model as a tensor-in, tensor-out graph. |
| [pixel_batch.py](./pixel_batch.py) | `PixelBatch`, preprocessing of PIL images or tensors by size, grouped by processed shape. |
| [image_processor.py](./image_processor.py) | `DetectionImageProcessor`, the processor protocol used. |
| [detection_model_output.py](./detection_model_output.py) | `DetectionModelOutput`, the model output protocol used. |
