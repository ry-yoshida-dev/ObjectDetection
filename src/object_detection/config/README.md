# config

## Overview

YAML presets, each naming weights with the settings they run with, loaded with `DETECTOR_PRESETS.load("detr/d_fine/medium_coco")`, `object-detect --preset detr/d_fine/medium_coco`, or `config@_global_: detr/d_fine/medium_coco` in the defaults list of a Hydra config whose `hydra.searchpath` holds `pkg://object_detection`. The folders mirror `backend` and its parameters. Every field of `DetectorSettings` is written out, so a Hydra override of any needs no `+`.

Weights are those of `DETECTION_WEIGHTS`, under Apache-2.0 except the AGPL-3.0 ones of `ultralytics`. To run others, replace `weights.name` and state their license in `weights.license`. Thresholds are starting points: 0.5 for the sigmoid-scored families, 0.7 for the softmax-scored DETR and YOLOS, 0.3 for YOLOX, as in its demo, and RTMDet, and 0.25 for `ultralytics`, the default of the library.

## Components

| Component | Weights | `dataset_class_set` |
| --------- | ------- | ------- |
| [detr/d_fine/](./detr/d_fine) | `dfine-{nano,small,medium,large,xlarge}-coco`, `dfine-{small,medium,xlarge}-obj2coco`, `dfine-large-obj2coco-e25`, `dfine-{small,medium,large,xlarge}-obj365` | `coco80`; `objects365` for `*_obj365` |
| [detr/rf_detr/](./detr/rf_detr) | `rf-detr-{nano,small,base,base-2,medium,large}` | `coco80` |
| [detr/rt_detr/](./detr/rt_detr) | `rtdetr_{r18vd,r34vd,r50vd,r101vd}`, `rtdetr_{r18vd,r50vd,r101vd}_coco_o365` | `coco80` |
| [detr/rt_detr_v2/](./detr/rt_detr_v2) | `rtdetr_v2_{r18vd,r34vd,r50vd,r101vd}` | `coco80` |
| [detr/lw_detr/](./detr/lw_detr) | `lwdetr_{tiny,small,medium,large,xlarge}_60e_coco`, `lwdetr_*_30e_objects365` | `coco80`; `objects365` for `*_objects365` |
| [detr/detr/](./detr/detr) | `detr-resnet-{50,101}` | `coco80` |
| [detr/deformable_detr/](./detr/deformable_detr) | `deformable-detr`, `-with-box-refine`, `-with-box-refine-two-stage`, `-single-scale` | `coco80` |
| [detr/conditional_detr/](./detr/conditional_detr) | `conditional-detr-resnet-50` | `coco80` |
| [detr/dab_detr/](./detr/dab_detr) | `dab-detr-resnet-50` | `coco80` |
| [detr/yolos/](./detr/yolos) | `yolos-{tiny,small}` | `coco80` |
| [yolox/](./yolox) | `yolox-{nano,tiny,s,m,l,x,darknet53}` | `coco80` |
| [rtmdet/](./rtmdet) | `rtmdet-{nano,m}-person` | `person` |
| [ultralytics/](./ultralytics) | `yolo26{n,s,m,l,x}`, `yolo11{n,s,m,l,x}` | `coco80` |

## Examples

```yaml
detector:
  backend: detr
  parameters:
    family: d_fine
  weights:
    name: dfine-nano-coco
    license: null
    revision: null
    is_pickle_allowed: false
  dataset_class_set: coco80
  execution:
    device: auto
    precision: float32
    batch_size: 8
    runtime: pytorch
    onnx_runtime:
      accelerator: auto
      tensorrt:
        is_fp16_enabled: false
        is_bf16_enabled: false
        engine_cache_directory: null
        timing_cache_directory: null
        max_workspace_bytes: null
        builder_optimization_level: 3
      cuda:
        memory_limit_bytes: null
        arena_extend_strategy: next_power_of_two
        convolution_algorithm_search: exhaustive
        is_tf32_enabled: true
      coreml:
        compute_units: all
        model_format: ml_program
        specialization_strategy: default
        is_low_precision_gpu_accumulation_allowed: false
        model_cache_directory: null
        fixed_batch_size: null
    triton_url: localhost:8000
    triton_protocol: http
  post_processing:
    confidence_threshold: 0.5
    max_detections: 300
    class_names: []
```
