# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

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
