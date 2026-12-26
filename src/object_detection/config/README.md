# config

## Overview

YAML presets of every backend, one directory per `DetectorBackend` and one file per checkpoint, loaded with `PresetCatalog.load(backend, name)`, `PresetCatalog.load_file(path)` or `object-detect --preset backend/name`. Every file has a `detector` section with all fields of `DetectorSettings`. Every checkpoint is published under Apache-2.0 on the Hugging Face Hub and ships `model.safetensors`; its full licensing, training data terms included, is declared in [licensing](../licensing/README.md). `revision: null` loads the `main` branch; set a commit hash to pin the weights. Thresholds are starting points: 0.5 for the sigmoid-scored families and 0.7 for the softmax-scored DETR and YOLOS. In a Hydra config, add `pkg://object_detection` to `hydra.searchpath` and choose a preset with `config@_global_: d_fine/medium_coco` in the defaults list (see the root README). `onnx_runtime` chooses the ONNX Runtime accelerator (`auto` follows `device`; `tensorrt`, `cuda`, `coreml`, `cpu`) and the options of each provider, every one written out so that a Hydra override such as `detector.onnx_runtime.tensorrt.is_fp16_enabled=true` needs no `+`.

## Components

| Component | Checkpoints | Label set |
| --------- | ----------- | --------- |
| [d_fine/](./d_fine) | `ustc-community/dfine-{nano,small,medium,large,xlarge}-coco`, `dfine-{small,medium,xlarge}-obj2coco`, `dfine-large-obj2coco-e25`, `dfine-{small,medium,large,xlarge}-obj365` | COCO; Objects365 for `*_obj365` |
| [rf_detr/](./rf_detr) | `Roboflow/rf-detr-{nano,small,base,base-2,medium,large}` | COCO |
| [rt_detr/](./rt_detr) | `PekingU/rtdetr_{r18vd,r34vd,r50vd,r101vd}`, `rtdetr_{r18vd,r50vd,r101vd}_coco_o365` | COCO |
| [rt_detr_v2/](./rt_detr_v2) | `PekingU/rtdetr_v2_{r18vd,r34vd,r50vd,r101vd}` | COCO |
| [lw_detr/](./lw_detr) | `AnnaZhang/lwdetr_{tiny,small,medium,large,xlarge}_60e_coco`, `lwdetr_*_30e_objects365` | COCO; Objects365 for `*_objects365` |
| [detr/](./detr) | `facebook/detr-resnet-{50,101}` | COCO |
| [deformable_detr/](./deformable_detr) | `SenseTime/deformable-detr`, `-with-box-refine`, `-with-box-refine-two-stage`, `-single-scale` | COCO |
| [conditional_detr/](./conditional_detr) | `microsoft/conditional-detr-resnet-50` | COCO |
| [dab_detr/](./dab_detr) | `IDEA-Research/dab-detr-resnet-50` | COCO |
| [yolos/](./yolos) | `hustvl/yolos-{tiny,small}` | COCO |

## Examples

```yaml
detector:
  backend: d_fine
  weights_path: ustc-community/dfine-nano-coco
  revision: null
  dataset_label_set: coco
  batch_size: 8
  device: auto
  precision: float32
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
  triton_url: localhost:8000
  triton_protocol: http
  post_processing:
    confidence_threshold: 0.5
    max_detections: 300
    class_names: []
    nms_iou_threshold: null
    is_class_agnostic_nms: false
```
