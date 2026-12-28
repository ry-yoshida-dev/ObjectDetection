import argparse
import json
import os
import sys
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from itertools import batched
from pathlib import Path
from typing import ClassVar, TextIO

from geometry import Box2DFormat
from hugging_face_account import HubSettings
from image_container import HighBitDepth, ImageExtension, ImageFormat, ImageInput, ImageIterator
from inference_engine import Device, Precision, RuntimeKind, RuntimeSettings
from model_downloader import ModelDownloader, WeightsSettings
from omegaconf import OmegaConf

from ..backends import DetectorBackend
from ..backends.detector import ObjectDetector
from ..backends.loader import DetectorLoader
from ..backends.unusable_image_error import UnusableImageError
from ..classes import DatasetClassSet
from ..results.arrays import DetectionBatch
from ..settings.detector import DetectorSettings
from ..settings.post_processing import PostProcessing
from ..settings.presets import DETECTOR_PRESETS


class DetectCommand:
    """
    Command line detecting objects in image files and directories.

    Settings come from a packaged preset (``--preset detr/d_fine/medium_coco``), a YAML file in the preset format
    (``--config``) or weights with their backend (``--weights``, ``--backend detr``, ``--parameters family=d_fine`` and
    optionally ``--revision``, ``--dataset-class-set`` and ``--runtime``); the other options override them. Each image
    gets ``<stem>.json`` in the output directory, stating the dataset of the classes (``null`` for a model trained on
    its own) and the ``box_format`` of the boxes (the detector's own unless ``--box-format`` asks for another), and
    listing every detection with its box in absolute pixels, confidence, class name, class index (``Coco80Class`` for
    COCO) and dataset category id (``Coco90Class``). Weights are fetched with the token of ``HF_TOKEN`` or
    the stored login, those of the catalog at their pinned revision and verified against their digests;
    ``--hub-cache-directory`` and ``--offline`` choose the cache and forbid requests. Images are read one
    mini-batch at a time, upright as their EXIF orientation says; files that cannot be used are reported on the
    error stream and skipped. Invalid arguments and weights that cannot be loaded are reported before the output
    directory is made.

    Installed as the ``object-detect`` script.
    """

    IMAGE_EXTENSIONS: ClassVar[tuple[ImageExtension, ...]] = (
        ImageExtension.JPG,
        ImageExtension.JPEG,
        ImageExtension.PNG,
        ImageExtension.BMP,
        ImageExtension.WEBP,
        ImageExtension.GIF,
        ImageExtension.TIFF,
    )

    @classmethod
    def main(cls, arguments: Sequence[str] | None = None) -> None:
        """
        Run the command, printing results to standard output and warnings to standard error.

        Parameters
        ----------
        arguments : Sequence[str] | None
            Command-line arguments without the program name; ``None`` reads ``sys.argv``.
        """
        cls.run(sys.argv[1:] if arguments is None else arguments, sys.stdout, sys.stderr)

    @classmethod
    def run(cls, arguments: Sequence[str], output: TextIO, warnings: TextIO) -> None:
        """
        Parse the arguments, detect objects in every image and write the file of each one.

        Parameters
        ----------
        arguments : Sequence[str]
            Command-line arguments without the program name.
        output : TextIO
            Stream one summary line per image is written to.
        warnings : TextIO
            Stream skipped image files are reported on.

        Raises
        ------
        SystemExit
            If the arguments are invalid, e.g. a missing path, an unknown preset or invalid settings, the weights
            cannot be loaded, or the device or a library they need is missing.
        """
        parser: argparse.ArgumentParser = cls._parser()
        namespace: argparse.Namespace = parser.parse_args(arguments)
        if namespace.list_presets:
            output.write("\n".join(DETECTOR_PRESETS.names()) + "\n")
            return
        if not namespace.images or namespace.output_directory is None:
            parser.error("images and --output-directory are required.")
        try:
            image_paths: list[str] = ImageIterator.find_paths(
                namespace.images, is_recursive=namespace.recursive, extensions=cls.IMAGE_EXTENSIONS
            )
            ImageIterator.check_distinct_stems(image_paths)
            cls._check_output_directory(namespace.output_directory, image_paths)
            settings: DetectorSettings = cls._settings(parser, namespace)
            nms_iou_threshold: float | None = namespace.nms_iou_threshold
            if nms_iou_threshold is not None and not 0.0 <= nms_iou_threshold <= 1.0:
                raise ValueError(f"--nms-iou-threshold must be in [0, 1]. got {nms_iou_threshold}")
            hub_cache_directory: Path | None = namespace.hub_cache_directory
            detector: ObjectDetector = DetectorLoader.load(
                settings,
                ModelDownloader(
                    hub_settings=HubSettings(
                        cache_directory=None if hub_cache_directory is None else str(hub_cache_directory),
                        is_offline=bool(namespace.offline),
                    )
                ),
            )
        except (ImportError, OSError, KeyError, RuntimeError, TypeError, ValueError) as error:
            # str() of a KeyError is the repr of its message, and the first argument of an OSError only its number.
            message: str = str(error.args[0]) if isinstance(error, KeyError) and error.args else str(error)
            parser.error(message or repr(error))
        except Exception as error:
            # What libraries raise for a damaged file, such as YAMLError, InvalidProtobuf, SafetensorError and
            # UnpicklingError, has no other base in common.
            parser.error(f"cannot read the settings or weights: {type(error).__name__}: {error}")
        output_directory: Path = namespace.output_directory
        output_directory.mkdir(parents=True, exist_ok=True)
        images: ImageIterator = ImageIterator(
            ImageFormat.PIL,
            image_paths,
            high_bit_depth=HighBitDepth.RAISE,
            is_unreadable_skipped=True,
            warnings=warnings,
        )
        box_format: Box2DFormat | None = namespace.box_format
        unusable_count: int = 0
        for mini_batch in batched(images, detector.settings.execution.batch_size):
            read: list[tuple[str, ImageInput]] = [(images.pending_paths.popleft(), image) for image in mini_batch]
            paths, detected = cls._detect(detector, read, warnings)
            unusable_count += len(read) - len(paths)
            if detected is None:
                continue
            batch: DetectionBatch = (
                detected
                if nms_iou_threshold is None
                else detected.select(detected.rows_after_suppression(nms_iou_threshold))
            )
            for path, document in zip(
                paths, cls._documents(paths, batch, settings.dataset_class_set, box_format), strict=True
            ):
                text: str = json.dumps(document, indent=2, ensure_ascii=False)
                (output_directory / f"{Path(path).stem}.json").write_text(text + "\n", encoding="utf-8")
            output.write(
                "".join(cls._summary(path, result.class_names) for path, result in zip(paths, batch, strict=True))
            )
            output.flush()
        skipped_count: int = len(images.skipped) + unusable_count
        if skipped_count:
            warnings.write(f"skipped {skipped_count} of {len(image_paths)} image files.\n")

    @staticmethod
    def _check_output_directory(output_directory: Path, image_paths: Sequence[str]) -> None:
        absolute: Path = output_directory.absolute()
        existing: Path = next(path for path in (absolute, *absolute.parents) if path.exists())
        if not existing.is_dir():
            raise ValueError(
                f"--output-directory must be a directory. got {output_directory}, but {existing} is a file"
            )
        if not os.access(existing, os.W_OK | os.X_OK):
            raise ValueError(f"--output-directory must be writable. got {output_directory}, but {existing} is not")
        # A file system that ignores case finds a directory under its name in the other case, too.
        cased: Path | None = next(
            (path for path in (existing, *existing.parents) if path.name.swapcase() != path.name), None
        )
        if cased is None:
            return
        swapped: Path = cased.with_name(cased.name.swapcase())
        if not swapped.exists() or not swapped.samefile(cased):
            return
        # Such a file system also ignores in which of its Unicode forms an accented letter is written.
        stems: Counter[str] = Counter(unicodedata.normalize("NFC", Path(path).stem).casefold() for path in image_paths)
        repeated: list[str] = sorted(stem for stem, count in stems.items() if count > 1)
        if repeated:
            raise ValueError(
                f"images would overwrite each other's output, sharing the names {repeated} but for the case of letters."
            )

    @staticmethod
    def _detect(
        detector: ObjectDetector, images: Sequence[tuple[str, ImageInput]], warnings: TextIO
    ) -> tuple[list[str], DetectionBatch | None]:
        # Images the model cannot take are only found when their mini-batch is prepared, which is then done again
        # without them.
        remaining: list[tuple[str, ImageInput]] = list(images)
        while remaining:
            try:
                return [path for path, _ in remaining], detector.detect_images([image for _, image in remaining])
            except UnusableImageError as error:
                for position in error.positions:
                    warnings.write(f"skipping {remaining[position][0]}: {error}\n")
                remaining = [item for position, item in enumerate(remaining) if position not in error.positions]
        return [], None

    @classmethod
    def _parser(cls) -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="object-detect", description="Detect objects in images with any supported closed-set detector."
        )
        parser.add_argument("images", nargs="*", help="image files or directories")
        parser.add_argument("--output-directory", type=Path, help="directory receiving <stem>.json")
        parser.add_argument("--recursive", action="store_true", help="search sub-directories too")
        parser.add_argument("--preset", help="packaged preset, e.g. detr/d_fine/medium_coco")
        parser.add_argument("--config", type=Path, help="YAML file in the preset format")
        parser.add_argument(
            "--weights",
            help="catalog weights, or others in a form --backend takes, such as a local file; needs --backend",
        )
        parser.add_argument("--revision", help="branch, tag or commit of the Hub repository --weights names")
        parser.add_argument(
            "--backend", type=DetectorBackend, choices=list(DetectorBackend), help="implementation running --weights"
        )
        parser.add_argument(
            "--parameters",
            nargs="+",
            metavar="NAME=VALUE",
            help="parameters of --backend as in a preset, e.g. family=d_fine",
        )
        parser.add_argument(
            "--dataset-class-set",
            type=DatasetClassSet,
            choices=list(DatasetClassSet),
            help="classes of the dataset --weights was trained on; omitted for a model trained on its own classes",
        )
        parser.add_argument(
            "--runtime",
            type=RuntimeKind,
            choices=list(RuntimeKind),
            help="framework running --weights; omitted is pytorch, and ONNX files need onnx",
        )
        parser.add_argument("--classes", nargs="+", help="class names to detect, e.g. person car")
        parser.add_argument("--confidence-threshold", type=float)
        parser.add_argument("--max-detections", type=int)
        parser.add_argument("--nms-iou-threshold", type=float, help="enable non-maximum suppression at this IoU")
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--device", type=Device, choices=list(Device))
        parser.add_argument("--precision", type=Precision, choices=list(Precision))
        parser.add_argument(
            "--box-format",
            type=Box2DFormat,
            choices=list(Box2DFormat),
            metavar="FORMAT",
            help=f"format of the written boxes, one of {', '.join(box_format.value for box_format in Box2DFormat)}; "
            + "omitted keeps the detector's own",
        )
        parser.add_argument("--hub-cache-directory", type=Path, help="Hugging Face cache; omitted uses HF_HUB_CACHE")
        parser.add_argument("--offline", action="store_true", help="load checkpoints from the Hugging Face cache only")
        parser.add_argument("--list-presets", action="store_true", help="print the packaged presets and exit")
        return parser

    @classmethod
    def _settings(cls, parser: argparse.ArgumentParser, namespace: argparse.Namespace) -> DetectorSettings:
        sources: list[object] = [namespace.preset, namespace.config, namespace.weights]
        if sum(source is not None for source in sources) != 1:
            parser.error("exactly one of --preset, --config or --weights is required.")
        weights_options: list[object] = [
            namespace.revision,
            namespace.backend,
            namespace.parameters,
            namespace.dataset_class_set,
            namespace.runtime,
        ]
        if namespace.weights is None and any(option is not None for option in weights_options):
            parser.error(
                "--revision, --backend, --parameters, --dataset-class-set and --runtime only apply to --weights."
            )
        settings: DetectorSettings
        if namespace.preset is not None:
            settings = DETECTOR_PRESETS.load(namespace.preset)
        elif namespace.config is not None:
            settings = DETECTOR_PRESETS.load_file(namespace.config)
        else:
            if namespace.backend is None:
                parser.error("--weights needs --backend.")
            assignments: list[str] = [] if namespace.parameters is None else namespace.parameters
            settings = DetectorSettings(
                backend=namespace.backend,
                parameters={str(name): value for name, value in OmegaConf.from_dotlist(assignments).items()},
                weights=WeightsSettings(name=str(namespace.weights), revision=namespace.revision),
                dataset_class_set=namespace.dataset_class_set,
                execution=RuntimeSettings(
                    runtime=RuntimeKind.PYTORCH if namespace.runtime is None else namespace.runtime
                ),
            )
        execution: RuntimeSettings = settings.execution
        post_processing: PostProcessing = settings.post_processing
        post_processing = replace(
            post_processing,
            class_names=post_processing.class_names if namespace.classes is None else tuple(namespace.classes),
            confidence_threshold=post_processing.confidence_threshold
            if namespace.confidence_threshold is None
            else namespace.confidence_threshold,
            max_detections=post_processing.max_detections
            if namespace.max_detections is None
            else namespace.max_detections,
        )
        return replace(
            settings,
            post_processing=post_processing,
            execution=replace(
                execution,
                batch_size=execution.batch_size if namespace.batch_size is None else namespace.batch_size,
                device=execution.device if namespace.device is None else namespace.device,
                precision=execution.precision if namespace.precision is None else namespace.precision,
            ),
        )

    @staticmethod
    def _documents(
        paths: Sequence[str], batch: DetectionBatch, dataset: DatasetClassSet | None, box_format: Box2DFormat | None
    ) -> list[dict[str, object]]:
        # Every field is converted and listed once for the whole mini-batch, then cut into the rows of each image.
        written_format: Box2DFormat = batch.boxes.box_format if box_format is None else box_format
        written: DetectionBatch = batch.with_box_format(written_format)
        columns: list[tuple[str, list[object]]] = [
            ("class_name", list(written.class_names)),
            ("class_index", written.class_indices.tolist()),
            ("category_id", written.category_ids.tolist()),
            ("confidence", written.confidences.tolist()),
            ("box", written.boxes.value.tolist()),
        ]
        offsets: list[int] = written.row_groups.offsets.tolist()
        return [
            {
                "image": path,
                "width": image_size.width,
                "height": image_size.height,
                "class_set": None if dataset is None else dataset.value,
                "box_format": written_format.value,
                "detections": [
                    {name: values[row] for name, values in columns}
                    for row in range(offsets[position], offsets[position + 1])
                ],
            }
            for position, (path, image_size) in enumerate(zip(paths, written.image_sizes, strict=True))
        ]

    @staticmethod
    def _summary(path: str, class_names: Sequence[str]) -> str:
        counts: Counter[str] = Counter(class_names)
        listed: str = ", ".join(f"{count} {name}" for name, count in counts.most_common())
        return f"{path}: {len(class_names)} detections{f' ({listed})' if listed else ''}\n"
