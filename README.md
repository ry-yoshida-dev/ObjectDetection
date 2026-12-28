# ObjectDetection

## Overview

`object_detection` puts closed-set object detectors behind one interface, so that models are swapped and compared by configuration alone. An application calls an `ObjectDetector` and reads a `DetectionBatch`: boxes in absolute pixels, confidences, and classes as indices of an enum such as `Coco80Class` of [ObjectDetectionFormat](https://github.com/ry-yoshida-dev/ObjectDetectionFormat), the same for every model trained on that dataset. The model is chosen by `DetectorSettings`, normally loaded from a YAML [preset](src/object_detection/config/README.md).

| `backend` | Models | Runs | Classes of the packaged weights | License of the weights |
| --------- | ------ | ---- | ------------------------------- | ---------------------- |
| [`detr`](src/object_detection/backends/detr/README.md) | DETR and its successors, listed below | PyTorch; some also ONNX Runtime and Triton | `Coco80Class`, `Objects365Class` | Apache-2.0 |
| [`yolox`](src/object_detection/backends/yolox/README.md) | YOLOX, also ByteTrack's | PyTorch, ONNX Runtime, Triton | `Coco80Class` | Apache-2.0 |
| [`rtmdet`](src/object_detection/backends/rtmdet/README.md) | RTMDet | ONNX Runtime, Triton | `PersonClass` | Apache-2.0 |
| [`ultralytics`](src/object_detection/backends/ultralytics/README.md) | YOLO26, YOLO11 and others of the Ultralytics library | ONNX Runtime, PyTorch | `Coco80Class` | AGPL-3.0 |

The Ultralytics library is under AGPL-3.0 as well, and is used only when the extra `ultralytics` is installed and this backend is chosen. Presets are named by backend and file, such as `yolox/s_coco`, `rtmdet/nano_person` and `ultralytics/yolo26n_coco`.

The `detr` backend runs these families from Hugging Face `transformers` checkpoints:

| Family | Models | ONNX / Triton | Presets |
| ------ | ------ | :-----------: | ------- |
| `d_fine` | D-FINE | - | `nano_coco` ... `xlarge_coco`, `*_obj2coco`, `*_obj365` |
| `rf_detr` | RF-DETR (Apache-2.0 sizes) | yes | `nano`, `small`, `base`, `base_2`, `medium`, `large` |
| `rt_detr` | RT-DETR | - | `r18vd`, `r34vd`, `r50vd`, `r101vd`, `*_coco_o365` |
| `rt_detr_v2` | RT-DETRv2 | - | `r18vd`, `r34vd`, `r50vd`, `r101vd` |
| `lw_detr` | LW-DETR | yes | `tiny_coco` ... `xlarge_coco`, `*_objects365` |
| `detr` | DETR | yes | `resnet_50`, `resnet_101` |
| `deformable_detr` | Deformable DETR | - | `base`, `box_refine`, `box_refine_two_stage`, `single_scale` |
| `conditional_detr` | Conditional DETR | yes | `resnet_50` |
| `dab_detr` | DAB-DETR | - | `resnet_50` |
| `yolos` | YOLOS | yes | `tiny`, `small` |

Its presets are named by family too: `detr/d_fine/nano_coco`. Families marked in the ONNX / Triton column also run on ONNX Runtime or a Triton Inference Server after an [export](src/object_detection/backends/detr/export/README.md).

Every preset names pinned weights, verified when downloaded, whose license and [terms of the training data](src/object_detection/backends/detr/weights/README.md) are declared; an intended use can be checked against them before anything is downloaded. Local weights load too, and with `detr` other Hub repositories.

`DetectorLoader` loads the detector of the settings, and only then imports its backend.

`detect_tensors` takes images already on the GPU and leaves the [detections](src/object_detection/results/tensors/README.md) there for a second stage. Data a model predicts next to its boxes, such as Re-ID embeddings or keypoints, follows the detections [by row](src/object_detection/results/README.md).

## Installation

The package and its sibling packages are published on the `ry-yoshida-dev` package index:

```bash
uv pip install object-detection --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

From a checkout, with the same index:

```bash
uv pip install .
uv pip install ".[timm]"  # needed by the real DETR, Deformable DETR, Conditional DETR and DAB-DETR checkpoints
uv pip install ".[onnx]"  # ONNX Runtime, which the yolox and rtmdet presets need, and ONNX export
uv pip install ".[onnx,triton]"  # also the Triton Inference Server client
uv pip install ".[ultralytics]"  # the Ultralytics library, under AGPL-3.0
```

## Usage

```python
from object_detection_format import Coco80Class

from object_detection import DETECTOR_PRESETS, DetectorLoader, PostProcessing

detector = DetectorLoader.load(DETECTOR_PRESETS.load("detr/d_fine/small_coco"))

result = detector.detect(image)  # PIL image or an image-container image
print((result.class_indices == Coco80Class.PERSON).sum(), "people")
for detection in result:
    print(detection.class_name, detection.class_index == Coco80Class.DOG, detection.confidence, detection.box.value)

batch = detector.detect_images(images, PostProcessing(confidence_threshold=0.3, class_names=("person", "motorbike")))
for result in batch:  # one DetectionResult per image, viewing the packed arrays
    print(result.image_size, len(result))
batch = batch.select(batch.rows_after_suppression(0.6))  # whole batch at once
crops = batch.roi_boxes()  # (N, 5): image index and corners
```

COCO has two numberings. `class_indices` are `Coco80Class` values, 0 to 79 without gaps, whatever the checkpoint's own output columns are. `category_ids` are `Coco90Class` values, the 1 to 90 of COCO annotation and result files. The same class has the same member name in both, `Coco80Class.STOP_SIGN.coco90` converts, and comparing one numbering with the other's enum finds the wrong objects:

```python
batch.class_indices == Coco80Class.STOP_SIGN  # 11
batch.category_ids == Coco90Class.STOP_SIGN  # 13
```

`class_names` accepts every name and alias of a class, in any case and with any separators, in code as in configuration files.

Keep detections on the GPU, e.g. to crop people for a pose model with `torchvision.ops.roi_align`:

```python
import dataclasses

from torchvision.ops import roi_align

from inference_engine import Device, RuntimeSettings

settings = dataclasses.replace(
    DETECTOR_PRESETS.load("detr/d_fine/small_coco"), execution=RuntimeSettings(device=Device.CUDA)
)
frames = frames_uint8.cuda()  # (B, 3, H, W) RGB uint8, e.g. decoded on the GPU
candidates = DetectorLoader.load(settings).detect_tensors(frames, PostProcessing(class_names=("person",)))
people = candidates.pack(candidates.valid_rows())  # the only wait for the GPU
crops = roi_align(frames.float(), people.roi_boxes(), output_size=(256, 192), aligned=True)
batch = candidates.to_batch()  # NumPy DetectionBatch with one host transfer
```

Check an intended use against the licensing before loading, with the Hub access of one downloader:

```python
from hugging_face_account import HubSettings
from license_kit import IntendedUse, License, UseAssessment, UsePolicy
from model_downloader import ModelDownloader, WeightsSettings

from object_detection import DETECTION_WEIGHTS, DetectorBackend, DetectorSettings

use = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=True,
    is_offered_over_network=False,
)
settings = DETECTOR_PRESETS.load("detr/rt_detr/r50vd")
# DetectorLoader.load(settings, ModelDownloader(use_policy=UsePolicy(intended_use=use))) raises UseRestrictionError: the
# COCO and ImageNet terms leave commercial use and redistribution open.
downloader = ModelDownloader(
    hub_settings=HubSettings(is_offline=True), use_policy=UsePolicy(intended_use=use, is_unspecified_accepted=True)
)
detector = DetectorLoader.load(settings, downloader)
# Attribution of Apache-2.0 and of the COCO annotations:
for requirement in UseAssessment.of(detector.license, use).requirements:
    print(requirement.license.short_title, requirement.obligation)
print(DETECTION_WEIGHTS.get(settings.weights.name).origin)

own = DetectorSettings(
    backend=DetectorBackend.DETR,
    parameters={"family": "d_fine"},
    weights=WeightsSettings(name="checkpoints/helmets", license=License.MIT),
)
detector = DetectorLoader.load(own, downloader)  # local weights, checked against the license stated
```

Build everything from one [Hydra](https://hydra.cc) config with `DetectionConfig`: each section maps one-to-one onto a dataclass (`detector` onto `DetectorSettings`, `model_downloader` onto `model_downloader.ModelDownloader` with its `hub_settings`, `use_policy` onto `license_kit.UsePolicy`, the downloader's use policy, `visualizer` onto `VisualizerConfig`), built strictly with [DictConfigHandler](https://github.com/ry-yoshida-dev/DictConfigHandler) (a float field needs a float, unknown keys fail). Only `detector` is required; the packaged presets are chosen in the defaults list:

```yaml
# conf/config.yaml
defaults:
  - config@_global_: detr/d_fine/medium_coco  # any packaged preset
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

from object_detection import DetectionConfig, DetectorLoader


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    config = DetectionConfig.from_config(cfg)
    detector = DetectorLoader.load(config.detector, config.model_downloader)
    visualizer = config.visualizer.build()
```

```bash
python app.py detector.post_processing.confidence_threshold=0.4 model_downloader.hub_settings.is_offline=true
python app.py config@_global_=detr/rf_detr/base "detector.post_processing.class_names=[person,car]"
```

Export a checkpoint once, then run it on ONNX Runtime:

```python
from pathlib import Path

from inference_engine import RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings
from object_detection import DetectorExporter

settings = DETECTOR_PRESETS.load("detr/rf_detr/base")
DetectorExporter().export(settings, Path("exports/rf_detr_base"))
exported = dataclasses.replace(
    settings,
    weights=WeightsSettings(name="exports/rf_detr_base"),
    execution=RuntimeSettings(runtime=RuntimeKind.ONNX),
)
detector = DetectorLoader.load(exported)
```

`execution.onnx_runtime` chooses the ONNX Runtime accelerator, which must suit `device` (`auto` follows it), and the options of its providers; e.g. TensorRT with FP16 kernels and a cache for its engines, from a Hydra command line (see [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) for every option):

```bash
python app.py detector.execution.device=cuda detector.execution.runtime=onnx detector.weights.name=exports/rf_detr_base \
    detector.execution.onnx_runtime.accelerator=tensorrt detector.execution.onnx_runtime.tensorrt.is_fp16_enabled=true \
    detector.execution.onnx_runtime.tensorrt.engine_cache_directory=/var/cache/trt
```

Detect over a directory from the command line, writing one JSON file per image:

```bash
object-detect --preset detr/d_fine/small_coco --classes person car --output-directory detections images/
object-detect --preset detr/detr/resnet_50 --box-format xywh --offline --output-directory detections images/
object-detect --list-presets
```

Draw results; line widths, font sizes and paddings are ratios of the image diagonal, so the drawing looks the same at every resolution:

```python
from image_drawing import ChannelOrder

from object_detection import DetectionStyle, DetectionVisualizer

drawing = DetectionVisualizer().draw(image, result)  # PIL image in, PIL image out
drawing = DetectionVisualizer(DetectionStyle(fill_opacity=0.18)).draw(frame, result, channel_order=ChannelOrder.BGR)
japanese = DetectionVisualizer(DetectionStyle(font_path="NotoSansCJK-Bold.ttc"))  # fonts covering CJK names
```

Colors are stable per class (`ColorMode.BY_CLASS`), or differ between the detections of an image with `ColorMode.BY_INSTANCE`. Labels take the first free position of `DetectionStyle.label_placement` around each outline (above-left, then inside, then the other corners), more confident detections first, so they never cover each other.

Catalog weights are downloaded from their publisher and verified against their pinned digests before anything loads them. With `detr`, `transformers` reads them from `safetensors` only; another Hub repository is loaded by `transformers` itself, pinned with `weights.revision`, and from a pickle only with `weights.is_pickle_allowed`.
