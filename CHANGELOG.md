# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.8.0] - 2026-12-31

### Changed

- ModelDownloader 0.8.0 is needed, whose declaration of weights is not compatible with earlier versions.

## [0.7.1] - 2026-12-29

### Fixed

- `yolox`, `rtmdet` and `ultralytics` load ONNX files that write an open batch, height or width as -1 again.
- The `ultralytics` backend copies only images with an EXIF orientation, which saves about 3 ms per 1080p image.

## [0.7.0] - 2026-12-29

### Changed

- Needs DictConfigHandler 0.3.1, ImageContainer 0.5.1, ImageTools 0.3.0, InferenceEngine 0.8.0, ModelDownloader 0.6.0 and ModelLoader 0.2.0.
- The presets list `fixed_batch_size` of the Core ML settings.
- **Breaking:** `select` of detections raises `IndexError` for negative rows, as its documentation says for rows that do
  not exist, instead of counting them from the end; packed tensors check this on the CPU only.
- **Breaking:** the `ultralytics` backend refuses to load an ONNX file of a fixed input size with other `input_width` and
  `input_height`, which the library ignored.
- **Breaking:** `dab_detr` is refused in `float16` and `bfloat16` when it is loaded, instead of failing on the first image:
  `transformers` cannot run it.
- **Breaking:** `yolox` and `rtmdet` refuse, when they are loaded, an ONNX file of a fixed input size with other
  `input_width` and `input_height`, which failed on the first image.
- An image too elongated for a `detr` model raises `UnusableImageError`, a `ValueError` with the positions of such images
  among all given to the detector.
- **Breaking:** `yolox`, `rtmdet` and `ultralytics` return at most as many rows per image as the model can detect,
  however large `max_detections` is, instead of filling all of `max_detections` with zeros.
- **Breaking:** `PaddedDetectionTensors.pack` raises `TypeError` for a mask and `IndexError` for negative rows, instead of
  counting every row to the first image.
- `PaddedDetectionTensors.concatenate` joins parts with different numbers of rows per image.
- Boxes wholly outside the image no longer count towards `max_detections` or suppress visible ones in `yolox` and
  `rtmdet`, so an image can have more detections than before.

### Fixed

- Non-maximum suppression no longer removes detections because of another image of the batch or another class when a box
  reaches over the left or upper edge of its image. This affected `yolox`, `rtmdet` and `rows_after_suppression`.
- The `ultralytics` backend gives boxes in the pixels of the image as given. For PIL images opened from a file with an EXIF
  orientation, they were those of the turned image.
- The `ultralytics` backend marks boxes without an extent after clipping invalid, as the other backends do.
- A `detr` detector used from several threads no longer scales boxes to the image size of another thread.
- Queries whose scores are not a number no longer take the places of the other detections of a `detr` model.
- An image too elongated for a `detr` model that keeps the aspect ratio, such as more than about 83 to 1 for `yolos`, is
  named by its size in the `ValueError`, which only told of missing keys of the processor.
- `yolox` and `rtmdet` run an ONNX file of a fixed batch, as all published ones are, with any larger `batch_size`, which
  they lower to that of the file. Two images failed with an error of ONNX Runtime unless `batch_size` was 1.
- `object-detect` skips and reports an image the model cannot take, such as a very elongated one with `yolos`, instead of
  ending with a traceback and without the rest of the images.
- `object-detect` refuses an `--output-directory` that is a file, lies below one or cannot be written before it loads the
  weights.
- `object-detect` refuses images whose names differ only in the case of letters or the Unicode form. Where the file
  system ignores these, the detections of the first image were overwritten.
- `object-detect` reports damaged weights and settings files instead of ending with a traceback.
- `yolox`, `rtmdet` and `rows_after_suppression` suppress overlapping boxes also when another box of the batch is huge,
  infinite or not a number.
- `yolox` and `rtmdet` run an ONNX file of a fixed batch of several images on any number of images; it failed unless the
  number was a multiple of the batch.
- `object-detect` tells why loading failed for missing files, which gave only a number, and for a missing device or library,
  which ended in a traceback.
- The hint shown without Ultralytics installs with `uv` from the index of these packages, since `pip` can take packages of
  the same names from PyPI.

## [0.6.0] - 2026-12-28

### Added

- `PackedDetectionTensors.concatenate` joins the detections of several batches, as `PaddedDetectionTensors.concatenate`
  does.

## [0.5.0] - 2026-12-28

Needs InferenceEngine 0.6.0.

### Changed

- **Breaking:** what was called an export manifest is named after what it holds, as in InferenceEngine. The JSON files
  are unchanged, so existing exports load.

  | Before | After |
  | ------ | ----- |
  | `DetrExportManifest` | `ExportedDetrModels` |
  | `backends.detr.export.manifest` | `backends.detr.export.models` |

## [0.4.0] - 2026-12-28

### Changed

- **Breaking:** `weights` of the settings is the `WeightsSettings` of ModelDownloader, imported from `model_downloader`, and
  a loaded detector has the license of its weights, always set:

| Old | New |
| --- | --- |
| `weights: <name>` | `weights: {name: <name>}`, `detector.weights.name=<name>` on a Hydra command line |
| `weights_license` | `weights.license` |
| `parameters.revision` of `detr`, `--parameters revision=<revision>` | `weights.revision`, `--revision <revision>` |
| `ObjectDetector.use_assessment` | `ObjectDetector.license`; `license_kit.UseAssessment.of(detector.license, use)` gives the requirements of a use |

- **Breaking:** how a detector runs is in a section of its own, `execution`, which is the `RuntimeSettings` of
  InferenceEngine and the same for every model: `device`, `precision`, `batch_size`, `runtime`, `onnx_runtime`,
  `triton_url` and `triton_protocol` move there. `DetectorSettings(device=...)` is
  `DetectorSettings(execution=RuntimeSettings(device=...))`. Settings that give no `batch_size` run 16 images at once
  instead of 8; the presets keep theirs.
- `detr` checkpoints are declared and located by ModelDownloader and loaded by the new dependency ModelLoader. Pinned
  revisions, digests, licenses and dataset terms are unchanged.
- `detr` imports the `transformers` model of the family it runs only, instead of those of all ten.
- **Breaking:** detectors are dataclasses built by keyword. A subclass of `ObjectDetector` defines the property `device`.
- Exports of `detr` resize images on the device of the model, as every other detector does, instead of on the device the
  given tensors are on.
- `object-detect` reports weights that cannot be loaded as a usage error, before it makes the output directory.
- `DetectorExporter` refuses a checkpoint whose labels do not match `dataset_class_set` before its weights are loaded,
  since its export could not be loaded with these settings either.
- `is_pickle_allowed` of `weights` lets `detr` read a checkpoint without safetensors weights from its pickle.
- Depends on inference-engine 0.5.0, model-downloader 0.5.0, image-drawing 0.5.0, model-loader 0.1.0 and data-scaler,
  for its `FixedStandardizer`, and on image-tools, which holds `ImageSize` in place of image-size and whose
  `PaddedResizer` resizes the images for `yolox` and `rtmdet`.
- **Breaking:** classes are named after what they do or hold. `DetectionTensors` is now the base class of both tensor forms
  and is no longer imported from `object_detection`:

| Old | New |
| --- | --- |
| `DetectionTensors` | `PaddedDetectionTensors` |
| `results.tensor.TensorDetections` | `results.tensor.DetectionTensors` |
| `results.array.ArrayDetections` | `results.array.DetectionRows` |
| `backends.ultralytics.library.UltralyticsLibrary` | `backends.ultralytics.importer.UltralyticsImporter` |

- **Breaking:** checkpoints of every backend are exported by `object_detection.DetectorExporter`, which replaces
  `backends.detr.export.DetrExporter`: `DetrExporter().export(...)` is `DetectorExporter().export(...)` with the same
  arguments. Existing exports load unchanged.
- **Breaking:** `backends.detr.graph.DetrGraph` is `backends.detr.module.DetrModule`, and the `graph` argument of the
  detectors is `model`.
- **Breaking:** what was called a label set is a class set, since it holds classes. The names and values of the
  datasets are unchanged:

| Old | New |
| --- | --- |
| `LabelSet`, `DatasetLabelSet` | `ClassSet`, `DatasetClassSet` |
| `label_set` of detectors, detections and ONNX parameters | `class_set` |
| `dataset_label_set` of the settings and YAML | `dataset_class_set` |
| `--dataset-label-set` | `--dataset-class-set` |
| `label_set` in the written JSON | `class_set` |
| `object_detection.labels` | `object_detection.classes` |

- **Breaking:** modules have moved. Names imported from `object_detection` itself, settings, presets and exports are
  unchanged:

| Old | New |
| --- | --- |
| `object_detection.settings.DetectorSettings` | `object_detection.settings.detector.DetectorSettings` |
| `object_detection.post_processing`, `object_detection.presets` | `object_detection.settings.post_processing`, `object_detection.settings.presets` |
| `object_detection.config` | `object_detection.settings.config_file` |
| `object_detection.detector`, `object_detection.weights` | `object_detection.backends.detector`, `object_detection.backends.weights` |
| `object_detection.runtimes.onnx.letterbox` | `image_tools.PaddedResizer` and `object_detection.postprocessing.BoxRestorer` |
| `object_detection.runtimes.onnx.parameters.OnnxParameters` | `object_detection.backends.fixed_input_parameters.FixedInputParameters` |
| `object_detection.result` | `object_detection.results` |
| `object_detection.backends.detr.weights.tables` | `object_detection.backends.detr.weights` |
| `color_mode`, `draw_order` and `label_format` of `object_detection.visualization` | the same modules of `object_detection.visualization.style` |

### Added

- `yolox` runs PyTorch checkpoints (`.pth`) with `runtime: pytorch` and the parameter `architecture`, among them those of
  ByteTrack.
- The parameter `pixel_format` of `yolox`: `raw_bgr`, as before, or `imagenet_rgb` for weights trained on
  standardized images, such as ByteTrack's, which gave worse detections without an error.
- `ObjectDetector.device`, where the detector prepares images: `detect_tensors` takes tensors there without copying them
  first.

### Removed

- **Breaking:** settings hold values and load nothing. What a backend needs of them is checked when the detector is
  loaded, still before anything is downloaded, instead of when the settings are built:

| Old | New |
| --- | --- |
| `settings.build(model_downloader)` | `DetectorLoader.load(settings, model_downloader)` |
| `DetectionConfig.build()` | `DetectorLoader.load(config.detector, config.model_downloader)` |
| `DetectionConfig.build_visualizer()` | `config.visualizer.build()` |
| `box_format` of `DetectionResult`, `DetectionBatch`, `DetectionTensors` and `PackedDetectionTensors` | `boxes.box_format` |
| `DetectorSettings.is_catalog_weights` | `settings.weights.name in DETECTION_WEIGHTS` |
| `DetectorSettings.backend_parameters` | `DataclassInitializer.build(DetrParameters, settings.parameters)`, or `from_settings(settings)` of `RtmdetParameters`, `YoloxParameters` or `UltralyticsParameters` |
| `DetectorParameters`, `DetectorBackend.parameters_type` | `DetectorBackend.detector_class` |
| `runtimes.onnx.detector.OnnxDetector` | `YoloxDetector` and `RtmdetDetector` inherit `ObjectDetector` and share `ExportedModel`, `BoxRestorer` and `DetectionSelector` |
| `DetrParameters`, `RtmdetParameters`, `YoloxParameters`, `UltralyticsParameters` from the package of their backend | from its `parameters` module |

- **Breaking:** `ObjectDetector.__init__` takes `class_set` and `device` after the settings, in place of an overridden
  property `class_set`.
- **Breaking:** names of other packages are imported from there: `Device`, `Precision`, `RuntimeKind`,
  `OnnxAccelerator`, `OnnxExecutionProvider`, `OnnxRuntimeOptions`, `TensorRTOptions`, `CudaOptions`, `CoreMLOptions`,
  `TritonModelConfig` and `TritonProtocol` from `inference_engine`, `ImageInput` from `image_container`,
  `ImageSize` from `image_tools`, and `ScaledLength` and `ReferenceLength` from `image_drawing`, which computes the sizes
  in place of `ScaledLength.pixels` and `ReferenceLength.lengths`.
- **Breaking:** `DetrDetector.label_columns`, and the query indices `DetrQueryDecoder.decode` returned next to the
  detections, which no detector gave to its caller.
- **Breaking:** types inside `object_detection.backends` that only named values or carried them:

| Old | New |
| --- | --- |
| `detr.checkpoint.DetrCheckpointConfig` | `DetrFamily.check_configuration`, `model_class` and `is_softmax_scored`, and `DetrLabelColumns.from_configuration` |
| `detr.checkpoint.DetrLabelColumns` | `detr.label_columns.DetrLabelColumns` |
| `detr.class_scoring.DetrClassScoring` | `is_softmax_scored` of `DetrDetector` and `DetrQueryDecoder` |
| `DetrFamily.model_type` | `DetrFamily.model_class.config_class.model_type` |
| `detr.tensor_name.DetrTensorName` | `PIXEL_VALUES`, `LOGITS` and `PRED_BOXES` of `DetrModule` |
| `rtmdet.output_name.RtmdetOutputName` | `BOXES` and `LABELS` of `RtmdetDetector` |

- **Breaking:** what ModelDownloader and ModelLoader provide in place of `object_detection.backends.detr`:

| Old | New |
| --- | --- |
| `weights.DetrWeightsPublisher` | `model_downloader.TransformersWeightsFactory`, whose `weights` takes the files as one tuple |
| `weights.checkpoint_file.DetrCheckpointFile` | `model_downloader.TransformersFile`, with `PROCESSOR` as `IMAGE_PROCESSOR` |
| `checkpoint.DetrCheckpointSource.resolve(settings, parameters, model_downloader)` | `model_downloader.locate(DETECTION_WEIGHTS, settings.weights)` |
| `DetrCheckpointSource.keywords`, `use_assessment` | `keywords` and `license` of the `model_downloader.TransformersLocation` it returns |
| `DetrCheckpointSource.location`, `config_values()`, `load_processor()` | `location`, `load_configuration()` and `load_image_processor()` of `TransformersLoader(location.keywords)` |
| `DetrCheckpointSource.load_model()` | `TransformersLoader.load_model(family.model_class)`, with the `DetrFamily` of the checkpoint |

## [0.3.0] - 2026-12-27

### Added

- Classes are the enums of `object_detection_format`, whose values detections carry as class indices, so
  `batch.class_indices == Coco80Class.PERSON` selects people. `category_ids` are the dataset's own numbers, which for
  COCO are the 1 to 90 of `Coco90Class`.
- One mechanism for keeping detections: `rows_with_confidence`, `rows_of_classes`, `rows_by_confidence` and
  `rows_after_suppression` give rows, and `select(rows)` keeps them, on `DetectionResult`, `DetectionBatch` and
  `PackedDetectionTensors` alike. Embeddings, keypoints or other data with one row per detection follow as
  `values[rows]`.
- Backend `yolox`: YOLOX from the ONNX files its authors publish, with the presets
  `yolox/{nano,tiny,s,m,l,x,darknet53}_coco`.
- Backend `rtmdet`: RTMDet from ONNX files of OpenMMLab, with the presets `rtmdet/{nano,m}_person`, which detect people
  only. `DatasetLabelSet.PERSON` is their label set, `PersonClass`.
- Backend `ultralytics`: YOLO26, YOLO11 and the other detection models of the Ultralytics library, with the presets
  `ultralytics/yolo{26,11}{n,s,m,l,x}_coco`. Library and weights are under AGPL-3.0 and used only with the extra
  `ultralytics` installed.
- `object-detect --runtime`, the framework that runs `--weights`.
- `DetectionTensors.from_packed`, which gives every image the same number of rows.
- `DetectorParameters`: a backend's own settings are its own dataclass, built from `parameters` of the settings.

### Fixed

- `DetectionTensors.to_batch` and `PackedDetectionTensors.to_batch`, and with them `ObjectDetector.detect_images`, work
  on MPS, which has no float64. The fields are copied to the host bit for bit, still in one transfer.
- NumPy and tensor image containers in LAB order are converted to RGB with the right offsets.

### Changed

- **Breaking:** `backend` names the implementation, and what only it needs is in `parameters`. The model family and
  `revision` moved there: `backend: d_fine` with `revision: null` is `backend: detr` with
  `parameters: {family: d_fine, revision: null}`. The families are members of
  `backends.detr.DetrFamily` instead of `DetectorBackend`, whose member for them is `DETR`.
- **Breaking:** presets are named by backend, family and file: `detr/d_fine/medium_coco` in place of
  `d_fine/medium_coco`, also in Hydra defaults lists and for `object-detect --preset`.
- **Breaking:** `object-detect --backend d_fine` is `--backend detr --parameters family=d_fine`. `--list-presets` is in
  alphabetical order, and `label_set` in the written JSON is `null` for checkpoints trained on their own classes.
- **Breaking:** `PresetCatalog` is `DETECTOR_PRESETS`, a `dictconfig_handler.PresetCatalog`:
  `PresetCatalog.load(DetectorBackend.D_FINE, "nano_coco")` is `DETECTOR_PRESETS.load("detr/d_fine/nano_coco")`.
  In place of `weights_of`, use `DETECTION_WEIGHTS.get(settings.weights)`.
- **Breaking:** `dataset_label_set: coco` is `coco80`, and `DatasetLabelSet.COCO` is `COCO80`, also for
  `--dataset-label-set` and `label_set` in the written JSON.
- **Breaking:** `Detection.category` is the fields `class_index`, `class_name` and `category_id`.
  `DetectionResult.categories` is `class_indices`, `class_names` and `category_ids`.
- **Breaking:** names of Objects365 classes are lower case with spaces, as those of COCO are: `Person` is `person` and
  `Storage box` is `storage box`. Every former spelling is still found, and names match with any separators. Besides
  case, these change: `cabinet shelf`, `handbag satchel`, `picture frame`, `bowl basin`, `monitor tv`, `barrel bucket`,
  `pen pencil`, `blackboard whiteboard`, `orange tangerine`, `cutting chopping board`, `cigar cigarette`,
  `washing machine drying machine`, `wallet purse`, `router modem`, `tape measure ruler` and
  `cosmetics brush eyeliner pencil` had a slash, and `hot air balloon` had a hyphen. COCO names do not change.
- **Breaking:** the label set of detections is the enum itself, such as `Coco80Class`, or `CustomClasses` for a model
  with its own classes; `LabelSet` is the type of either. `DatasetLabelSet.COCO.label_set` is
  `DatasetLabelSet.COCO80.class_type`; `LabelSet.from_rows` is `CustomClasses` of `CustomClass`; `names` and
  `category_ids` are the methods `labels()` and `category_ids()`; `find_by_name` is `find`, which gives the class index.
  Members of the enums have the `label` and `category_id` of `category(i)`. For a class by its COCO number (was
  `find_by_category_id`), use `Coco80Class[Coco90Class(13).name]`.
- **Breaking:** results hold their boxes as `geometry.Boxes2D` and the rows of each image as
  `array_utility.RowGroups` or `inference_engine.TensorRowGroups`. `box_values` is `boxes.value`, `boxes_in(format)` is
  `boxes.to_format(format)`, `offsets`, `counts` and `detection_count` are `row_groups.offsets`, `row_groups.counts` and
  `row_groups.row_count`, and `from_counts` is `RowGroups.from_counts` with the constructor.
- **Breaking:** `filter_by_confidence`, `filter_by_class_names`, `sort_by_confidence` and `suppress` are
  `select(rows_with_confidence(...))`, `select(rows_of_classes(...))`, `select(rows_by_confidence())` and
  `select(rows_after_suppression(...))`. `select_images` of packed detections also returns the rows.
- **Breaking:** `DetectionTensors.packed()` is `pack(valid_rows())`, and `to` has no `is_non_blocking`.
- **Breaking:** `object_detection.tensor_result` is `object_detection.result.tensors`, and `result.detection_batch` and
  `result.detection_result` are `result.arrays`. `object_detection.detection_config` is `object_detection.config`,
  `visualization.visualizer_config` is `visualization.config`, and `options` is split into `backends.backend` and
  `post_processing`. Names imported from `object_detection` itself are unaffected.
- `object_detection.ImageSize` is the class of the package image-size, with the same fields and `from_image`.
- **Breaking:** exports are written by `backends.detr.export.DetrExporter`: `settings.export_onnx(directory)` is
  `DetrExporter().export(settings, directory)`, and `settings.export_triton(directory, prefix, config)` is
  `DetrExporter().export(settings, directory, GraphExportSettings(runtime=RuntimeKind.TRITON,
  triton_model_name_prefix=prefix, triton_model=config))` with the settings of InferenceEngine, which every package
  exports with. The manifest key `backend` is
  `family`; exports written before must be made again.
- **Breaking:** what only the DETR families use is in `backends.detr` and named so: `DetrCheckpointConfig`,
  `DetrCheckpointSource`, `DetrLabelColumns` (was `CheckpointLabelMap`), `DetrClassScoring`, `DetrQueryDecoder`,
  `DetrGraph` (was `DetectionGraph`), `DetrPixelBatch`, `DetrExportManifest` and `DetrWeightsPublisher` (was
  `CheckpointFamily`). `DetrDetector.load` is `from_checkpoint` and `DetectorExportLoader.load` in one.
- **Breaking:** `ObjectDetector` subclasses implement one `_detect_mini_batch` for images and tensors, returning
  `DetectionTensors`, and declare no `BACKENDS`.
- **Breaking:** `DetectionStyle.font_path` is a `str` instead of a `pathlib.Path`.
- `DetectionVisualizer` draws all boxes and all labels in one ImageDrawing call each. Drawings differ only for sizes
  relative to each box: translucent fills of overlapping boxes no longer add up when only their line widths differ, and
  labels of different font sizes are placed by confidence alone instead of size by size.
- Depends on array-utility 0.1.0, dataclass-initializer 0.2.0, dictconfig-handler 0.3.0, geometry 0.3.1,
  image-container 0.4.0, image-size 0.1.0, file-downloader 0.2.0, inference-engine 0.2.0 and
  object-detection-format 0.3.0, and no longer on PyYAML.

### Removed

- **Breaking:** `DatasetLabelSet.PASCAL_VOC` and its category table; no packaged checkpoint uses it.
- **Breaking:** `PostProcessing.nms_iou_threshold` and `PostProcessing.is_class_agnostic_nms`, also as configuration
  keys. Every preset left them off; `rows_after_suppression` still suppresses results, and
  `object-detect --nms-iou-threshold` applies it.
- **Breaking:** `Category` and `CategoryRow`, which described one class, and `LabelLayout`, which named the numbering of
  a checkpoint's outputs; the class enums and `DetrLabelColumns` replace them.
- **Breaking:** `object_detection.images`; use `image_container.PILImageContainer.from_input`.
- **Breaking:** `DetectionResult.from_xyxy` and `DetectionResult.empty`; use the constructor with
  `Boxes2D(xyxy, Box2DFormat.XYXY).clipped(width, height)`, and `DetectionBatch.empty(label_set, (size,))[0]`.
- **Breaking:** `DetectionBatch.to_results`; use `list(batch)`.
- **Breaking:** `QueryDecoder.decode` and `DecodedQueries`; `DetrQueryDecoder.decode` returns the `DetectionTensors` and
  the query of each row.
- **Breaking:** the protocols `DetectionImageProcessor` and `DetectionModelOutput`; `transformers` types them.
- **Breaking:** `track_ids` of `DetectionVisualizer.draw`, `DetectionVisualizer.draw_on` and `LabelFormat.texts`, and
  `LabelFormat.is_track_id_shown` and `track_id_prefix`. `ColorMode.BY_INSTANCE` colors by position in the result.
- **Breaking:** `DetectionStyle.confidence_threshold`; select the detections before drawing.
- **Breaking:** the style constructors `DetectionStyle.filled`, `bold`, `minimal`, `per_box` and `with_font`; pass the
  fields to `DetectionStyle`.
- **Breaking:** `DetectionStyleConfig`; `DetectionStyle` is itself the configuration section, with the same keys.
- **Breaking:** the aliases `ColorPalette` and `ContrastTextColor` of `color.CategoricalPalette` and
  `color.ReadableTextColor`, and `ReferenceLength.is_per_box`.

## [0.2.1] - 2026-12-27

### Fixed

- `object_detection.visualization` imports with Color 0.2.0, which removed `PaletteConfig`; 0.1.0 and 0.2.0 resolve that
  version when installed and fail to import.

### Changed

- **Breaking:** `DetectionStyleConfig.palette` is a `color.CategoricalPalette`: `{preset: okabe_ito}` is unchanged, and
  custom colors are written `colors: [{value: '#ff0000'}]` in place of `hex_colors: ['#ff0000']`.

## [0.2.0] - 2026-12-27

### Added

- `DETECTION_WEIGHTS`, the `model_downloader.ModelCatalog` of every packaged checkpoint: each Hugging Face
  repository pinned to a commit, with the SHA-256 digest and size of `model.safetensors`, `config.json` and
  `preprocessor_config.json`, the weights license, the training datasets and the origin. Catalog weights are found
  by name, such as `detr-resnet-50`, or by repository id, downloaded and verified before `transformers` loads them
  from the snapshot folder, offline without any request.
- `weights_license` on `DetectorSettings`: the `license_kit.License` of a local checkpoint or another Hub repository,
  checked against the use policy in place of `license_kit.UNDECLARED_LICENSE`; a `ValueError` for catalog weights.
  The presets write it as `null`.
- `PresetCatalog.weights_of`, the catalog weights of a preset.
- `CheckpointFamily`, which declares the pinned checkpoints of one owner and detector family.
- The ImageNet pre-training of the backbones, cited in each table: ImageNet-1K for DETR, Deformable DETR,
  Conditional DETR, DAB-DETR, YOLOS and the RT-DETR and RT-DETRv2 R18 and R34; ImageNet-1K and ImageNet-21K for
  D-FINE and the RT-DETR and RT-DETRv2 R50 and R101 (SSLD-distilled backbones); ImageNet-21K for RF-DETR (DINOv2 on
  LVD-142M). Redistributing these weights, and commercial or other non-research use, is `Permission.UNSPECIFIED`.
- The release workflow and the CI `install` job, which installs the package from the package index.

### Changed

- **Breaking:** `DetectorSettings.weights_path` is `weights`, and the presets name catalog weights, such as
  `weights: dfine-nano-coco`, instead of a repository and `revision: null`. `revision` applies only to Hub
  repositories the catalog does not declare, and is a `ValueError` for catalog weights; the presets no longer
  write it.
- **Breaking:** `DetectorSettings.build` takes only a `ModelDownloader`, which carries the Hub settings and the use
  policy; `None` takes `ModelDownloader()`. `export_onnx` and `export_triton` take `model_downloader` in place of
  `hub_settings`, `use_policy` and `licensing`.
- **Breaking:** `DetectionConfig` holds one `model_downloader`, built from a `model_downloader` section (with its
  `hub_settings`) and the `use_policy` section, in place of the `hub` and `use_policy` fields;
  `DetectionConfig.build` takes no arguments, and a token held in code is given with `HubSettings.with_token`.
- **Breaking:** `CheckpointSource.resolve` checks the intended use and finds the checkpoint of settings, holding the
  `from_pretrained` arguments of `HubSettings.pretrained_keywords` and the use assessment;
  `DetrDetector.from_checkpoint`, `DetectorOnnxExporter.export`, `DetectorOnnxExporter.export_triton` and
  `DetectorExportLoader.load` take a `ModelDownloader`.
- **Breaking:** the export manifest key `source_weights_path` is `source_weights`, the `weights` the export was made
  from, a catalog name for the presets; exports written before cannot be read and must be exported again. A loaded
  export is assessed against the catalog licensing of that checkpoint, or against `weights_license`.
- **Breaking:** the dependencies on the sibling packages are versions from the package index: license-kit 0.3.0,
  hugging-face-account 0.2.1 (temporarily the local checkout, until it is released), file-downloader 0.2.0 for the
  tests, model-downloader 0.2.0, dataclass-initializer 0.2.0, dictconfig-handler 0.2.0,
  color 0.1.1 and image-drawing 0.1.1.

### Removed

- **Breaking:** the `licensing` package: `CheckpointLicensing`, `CheckpointCatalog`, `UNDECLARED_LICENSE` (use
  `license_kit.UNDECLARED_LICENSE`), `CheckpointOrigin` (use `license_kit.WorkOrigin`) and `TrainingDataset` (use
  `license_kit.DatasetTerms`); `DETECTION_WEIGHTS` declares the same licensing.
- **Breaking:** `DetectorSettings.check_use` and `DetectorSettings.declared_licensing`; use
  `ModelDownloader.assess(DETECTION_WEIGHTS, settings.weights, licensing=settings.weights_license)` and
  `DETECTION_WEIGHTS.get(settings.weights)`.
- **Breaking:** `PresetCatalog.licensing`; use `PresetCatalog.weights_of`.
- **Breaking:** `CheckpointSource.of` and `CheckpointSource.local`; use `CheckpointSource.resolve`, or
  `HubSettings.pretrained_keywords` for a directory.
