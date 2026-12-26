# ObjectDetection

## Overview

`object_detection` puts closed-set object detectors behind one interface, so that models can be swapped and compared by changing configuration only. Application code calls one `ObjectDetector` and reads one `DetectionBatch` (the packed detections of many images, also the sequence of each image's `DetectionResult`), with [Geometry](https://github.com/ry-yoshida-dev/Geometry) boxes in absolute pixels whose `box_format` (XYXY, XYWH, ...) says how they are laid out, kept as each model's post-processing produces them (XYXY for every current backend) and converted only when asked, confidences in `[0, 1]`, and every detection tied to a canonical dataset category (label set, contiguous index, dataset category id, name). Which model runs is decided by a `DetectorSettings`, normally loaded from a YAML [preset](src/object_detection/config/README.md).

Checkpoints number their output columns differently: 80 contiguous COCO columns, 91 columns indexed by COCO category id with `N/A` or paper-only names at the gaps, or 366 Objects365 columns with a leading or trailing placeholder. A `CheckpointLabelMap` built from each checkpoint's `id2label` and checked against the canonical tables ([COCO, Objects365 v2, PASCAL VOC](src/object_detection/labels/README.md)) hides these differences, so placeholder columns are never reported and `class_names=("person",)` scores only the person column.

| Backend | Models | Scoring | ONNX / Triton | Presets |
| ------- | ------ | ------- | :-----------: | ------- |
| `d_fine` | D-FINE | sigmoid top-K | - | `nano_coco` ... `xlarge_coco`, `*_obj2coco`, `*_obj365` |
| `rf_detr` | RF-DETR (Apache-2.0 sizes) | sigmoid top-K | yes | `nano`, `small`, `base`, `base_2`, `medium`, `large` |
| `rt_detr` | RT-DETR | sigmoid top-K | - | `r18vd`, `r34vd`, `r50vd`, `r101vd`, `*_coco_o365` |
| `rt_detr_v2` | RT-DETRv2 | sigmoid top-K | - | `r18vd`, `r34vd`, `r50vd`, `r101vd` |
| `lw_detr` | LW-DETR | sigmoid top-K | yes | `tiny_coco` ... `xlarge_coco`, `*_objects365` |
| `detr` | DETR | softmax | yes | `resnet_50`, `resnet_101` |
| `deformable_detr` | Deformable DETR | sigmoid top-K | - | `base`, `box_refine`, `box_refine_two_stage`, `single_scale` |
| `conditional_detr` | Conditional DETR | sigmoid top-K | yes | `resnet_50` |
| `dab_detr` | DAB-DETR | sigmoid top-K | - | `resnet_50` |
| `yolos` | YOLOS | softmax | yes | `tiny`, `small` |

Every backend runs through `transformers`. Backends marked in the ONNX / Triton column also run on ONNX Runtime after `DetectorSettings.export_onnx`, or on a Triton Inference Server after `DetectorSettings.export_triton`, with the same results. Images of one size are preprocessed together on the device the model runs on, and images of different sizes are never padded together, so results do not depend on the batch.

On a GPU, `detect_tensors` takes image tensors already on the device and returns `DetectionTensors` that stay there, so a second stage (crops for a pose model, tracking) runs without copying through the host; ranking, thresholding and clipping never make the host wait for the GPU. See [tensor_result](src/object_detection/tensor_result/README.md) for what still synchronizes.

Every preset names a checkpoint of `DETECTION_WEIGHTS`, a [ModelDownloader](https://github.com/ry-yoshida-dev/ModelDownloader) catalog pinning each Hugging Face repository to a commit with the SHA-256 digest of every file loaded, and declaring with [License](https://github.com/ry-yoshida-dev/License) (`license_kit`) the license of its weights (Apache-2.0 for all), the terms of the datasets it was trained on (COCO, Objects365, and the ImageNet pre-training of its backbone where a source states it), and its authors, project and paper; see [weights](src/object_detection/weights/README.md). `build` takes one `ModelDownloader`, whose use policy is checked before anything is downloaded and whose [HuggingFaceAccount](https://github.com/ry-yoshida-dev/HuggingFaceAccount) `HubSettings` give the token source, cache and offline mode instead of environment variables. Local checkpoints and other Hub repositories load too, checked against the `weights_license` their settings declare, or as undeclared.

## Installation

The package and its sibling packages are published on the `ry-yoshida-dev` package index:

```bash
pip install object-detection --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

From a checkout, with the same index:

```bash
pip install .
pip install ".[timm]"  # needed by the real DETR, Deformable DETR, Conditional DETR and DAB-DETR checkpoints
pip install ".[onnx]"  # ONNX export and ONNX Runtime
pip install ".[onnx,triton]"  # also the Triton Inference Server client
```

## Usage

```python
import dataclasses

from object_detection import DetectorBackend, PostProcessing, PresetCatalog

detector = PresetCatalog.load(DetectorBackend.D_FINE, "small_coco").build()

result = detector.detect(image)  # PIL image or an image-container image
for detection in result:
    print(detection.category.category_id, detection.class_name, detection.confidence, detection.box.value)

people = detector.detect_images(images, PostProcessing(confidence_threshold=0.3, class_names=("person",)))
for result in people:  # one DetectionResult per image, viewing the packed arrays
    print(result.image_size, len(result))
crops = people.suppress(0.6).roi_boxes()  # whole batch at once: (N, 5) image index and corners
```

Keep detections on the GPU, e.g. to crop people for a pose model with `torchvision.ops.roi_align`:

```python
from torchvision.ops import roi_align

from object_detection import Device

detector = dataclasses.replace(PresetCatalog.load(DetectorBackend.D_FINE, "small_coco"), device=Device.CUDA).build()
frames = frames_uint8.cuda()  # (B, 3, H, W) RGB uint8, e.g. decoded on the GPU
people = detector.detect_tensors(frames, PostProcessing(class_names=("person",))).packed()  # one sync
crops = roi_align(frames.float(), people.roi_boxes(), output_size=(256, 192), aligned=True)
batch = detector.detect_tensors(frames).to_batch()  # NumPy DetectionBatch with one host transfer
```

Check an intended use against the licensing before loading, with the Hub access of one downloader:

```python
from hugging_face_account import HubSettings
from license_kit import IntendedUse, License, UsePolicy
from model_downloader import ModelDownloader

from object_detection import DetectorSettings

use = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=True,
    is_offered_over_network=False,
)
settings = PresetCatalog.load(DetectorBackend.RT_DETR, "r50vd")
# settings.build(ModelDownloader(use_policy=UsePolicy(intended_use=use))) raises UseRestrictionError: the COCO and
# ImageNet terms leave commercial use and redistribution open.
downloader = ModelDownloader(
    hub_settings=HubSettings(is_offline=True), use_policy=UsePolicy(intended_use=use, is_unspecified_accepted=True)
)
detector = settings.build(downloader)
for requirement in detector.use_assessment.requirements:  # attribution of Apache-2.0 and of the COCO annotations
    print(requirement.license.short_title, requirement.obligation)
print(PresetCatalog.weights_of(DetectorBackend.RT_DETR, "r50vd").origin)

own = DetectorSettings(backend=DetectorBackend.D_FINE, weights="checkpoints/helmets", weights_license=License.MIT)
detector = own.build(downloader)  # local weights, checked against the license they declare
```

Build everything from one [Hydra](https://hydra.cc) config with `DetectionConfig`: each section maps one-to-one onto a dataclass (`detector` onto `DetectorSettings`, `model_downloader` onto `model_downloader.ModelDownloader` with its `hub_settings`, `use_policy` onto `license_kit.UsePolicy`, the downloader's use policy, `visualizer` onto `VisualizerConfig`), built strictly with [DictConfigHandler](https://github.com/ry-yoshida-dev/DictConfigHandler) (a float field needs a float, unknown keys fail). Only `detector` is required; the packaged presets are chosen in the defaults list:

```yaml
# conf/config.yaml
defaults:
  - config@_global_: d_fine/medium_coco  # any packaged preset, backend/name
  - _self_

hydra:
  searchpath:
    - pkg://object_detection

model_downloader:
  hub_settings:
    credential: environment  # or stored, anonymous; tokens never go in config files
    cache_directory: null
    is_offline: false

use_policy:  # optional: checked before anything is downloaded
  intended_use: {is_commercial: true, is_research_only: false, is_used_for_ai_training: false, is_modified: false, is_combined: true, is_redistributed: true, is_offered_over_network: false}
  is_unspecified_accepted: true

visualizer:
  style:
    palette: {preset: okabe_ito}
    fill_opacity: 0.18
```

```python
import hydra
from omegaconf import DictConfig

from object_detection import DetectionConfig


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    config = DetectionConfig.from_config(cfg)
    detector = config.build()  # the detector, loaded with config.model_downloader
    visualizer = config.build_visualizer()
```

```bash
python app.py detector.post_processing.confidence_threshold=0.4 model_downloader.hub_settings.is_offline=true
python app.py config@_global_=rf_detr/base "detector.post_processing.class_names=[person]"
```

Export an exportable backend once, then run it on ONNX Runtime:

```python
from pathlib import Path

from object_detection import RuntimeKind

settings = PresetCatalog.load(DetectorBackend.RF_DETR, "base")
settings.export_onnx(Path("exports/rf_detr_base"))
detector = dataclasses.replace(settings, weights="exports/rf_detr_base", runtime=RuntimeKind.ONNX).build()
```

`onnx_runtime` chooses the ONNX Runtime accelerator, which must suit `device` (`auto` follows it), and the options of its providers; e.g. TensorRT with FP16 kernels and a cache for its engines, from a Hydra command line (see [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) for every option):

```bash
python app.py detector.device=cuda detector.runtime=onnx detector.weights=exports/rf_detr_base \
    detector.onnx_runtime.accelerator=tensorrt detector.onnx_runtime.tensorrt.is_fp16_enabled=true \
    detector.onnx_runtime.tensorrt.engine_cache_directory=/var/cache/trt
```

Detect over a directory from the command line, writing one JSON file per image:

```bash
object-detect --preset d_fine/small_coco --classes person car --output-directory detections images/
object-detect --preset detr/resnet_50 --box-format xywh --offline --output-directory detections images/
object-detect --list-presets
```

Draw results; line widths, font sizes and paddings are ratios of the image diagonal, so the drawing looks the same at every resolution:

```python
from pathlib import Path

from image_drawing import ChannelOrder

from object_detection import DetectionStyle, DetectionVisualizer

drawing = DetectionVisualizer().draw(image, result)  # PIL image in, PIL image out
drawing = DetectionVisualizer(DetectionStyle.filled()).draw(frame, result, channel_order=ChannelOrder.BGR)
japanese = DetectionVisualizer(DetectionStyle().with_font(Path("NotoSansCJK-Bold.ttc")))  # fonts covering CJK names
```

Colors are stable per class (`ColorMode.BY_CLASS`), or per track id with `ColorMode.BY_INSTANCE` and `draw(..., track_ids=...)`. Labels take the first free position of `DetectionStyle.label_placement` around each outline (above-left, then inside, then the other corners), more confident detections first, so they never cover each other.

Catalog weights are downloaded at their pinned commit and verified against their digests before `transformers` loads them from the snapshot folder, from `safetensors` only; another Hub repository is loaded by `transformers` itself, pinned with `revision` in the settings.
