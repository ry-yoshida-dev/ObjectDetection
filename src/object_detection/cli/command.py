import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, TextIO

from geometry import Box2DFormat
from hugging_face_account import HubSettings
from inference_engine import Device, Precision
from model_downloader import ModelDownloader

from ..labels import DatasetLabelSet
from ..options import DetectorBackend, PostProcessing
from ..preset_catalog import PresetCatalog
from ..result import DetectionBatch
from ..settings import DetectorSettings
from .image_file_stream import ImageFileStream
from .image_files import ImageFiles


class DetectCommand:
    """
    Command line detecting objects in image files and directories.

    Settings come from a packaged preset (``--preset d_fine/medium_coco``), a YAML file in the preset format
    (``--config``) or a backend and weights (``--backend``, ``--weights``, optionally ``--dataset-label-set``); the
    other options override them. Each image gets ``<stem>.json`` in the output directory, stating the ``box_format`` of
    its boxes (the detector's own unless ``--box-format`` asks for another) and listing every detection with its box in
    absolute pixels, confidence, class name, label set index and dataset category id. Checkpoints are fetched from the
    Hugging Face Hub with the token of ``HF_TOKEN`` or the stored login, catalog weights at their pinned revision and
    verified against their digests; ``--hub-cache-directory`` and ``--offline`` choose the cache and forbid requests.
    Images are read one mini-batch at a time, upright as their EXIF orientation says; files that cannot be used are
    reported on the error stream and skipped. Invalid arguments are reported before the model is loaded.

    Installed as the ``object-detect`` script.
    """

    PRESET_SEPARATOR: ClassVar[str] = "/"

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
            If the arguments are invalid, e.g. a missing path, an unknown preset or invalid settings.
        """
        parser: argparse.ArgumentParser = cls._parser()
        namespace: argparse.Namespace = parser.parse_args(arguments)
        if namespace.list_presets:
            cls._write_presets(output)
            return
        if not namespace.images or namespace.output_directory is None:
            parser.error("images and --output-directory are required.")
        try:
            image_paths: list[Path] = ImageFiles.find([Path(path) for path in namespace.images], namespace.recursive)
            cls._validate_output_names(image_paths)
            settings: DetectorSettings = cls._settings(parser, namespace)
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error.args[0]) if error.args else repr(error))
        output_directory: Path = namespace.output_directory
        output_directory.mkdir(parents=True, exist_ok=True)
        images: ImageFileStream = ImageFileStream(image_paths, warnings)
        hub_cache_directory: Path | None = namespace.hub_cache_directory
        model_downloader: ModelDownloader = ModelDownloader(
            hub_settings=HubSettings(
                cache_directory=None if hub_cache_directory is None else str(hub_cache_directory),
                is_offline=bool(namespace.offline),
            )
        )
        box_format: Box2DFormat | None = None if namespace.box_format is None else Box2DFormat(namespace.box_format)
        for batch in settings.build(model_downloader).iter_detect_batches(images):
            paths: list[Path] = [images.pending_paths.popleft() for _ in range(len(batch))]
            for path, document in zip(paths, cls._documents(paths, batch, box_format), strict=True):
                text: str = json.dumps(document, indent=2, ensure_ascii=False)
                (output_directory / f"{path.stem}.json").write_text(text + "\n", encoding="utf-8")
            output.write(
                "".join(cls._summary(path, result.class_names) for path, result in zip(paths, batch, strict=True))
            )
            output.flush()
        if images.skipped_paths:
            warnings.write(f"skipped {len(images.skipped_paths)} of {len(image_paths)} image files.\n")

    @classmethod
    def _parser(cls) -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="object-detect", description="Detect objects in images with any supported closed-set detector."
        )
        parser.add_argument("images", nargs="*", help="image files or directories")
        parser.add_argument("--output-directory", type=Path, help="directory receiving <stem>.json")
        parser.add_argument("--recursive", action="store_true", help="search sub-directories too")
        parser.add_argument("--preset", help="packaged preset as backend/name, e.g. d_fine/medium_coco")
        parser.add_argument("--config", type=Path, help="YAML file in the preset format")
        parser.add_argument(
            "--weights", help="catalog weights, Hugging Face Hub model id or local checkpoint; needs --backend"
        )
        parser.add_argument("--backend", type=DetectorBackend, choices=list(DetectorBackend))
        parser.add_argument(
            "--dataset-label-set",
            type=DatasetLabelSet,
            choices=list(DatasetLabelSet),
            help="dataset --weights was trained on; omitted takes the checkpoint's own labels",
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
            choices=[box_format.value for box_format in Box2DFormat],
            help="format of the written boxes; omitted keeps the detector's own (xyxy for every current backend)",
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
        if namespace.weights is None and (namespace.backend is not None or namespace.dataset_label_set is not None):
            parser.error("--backend and --dataset-label-set only apply to --weights.")
        settings: DetectorSettings
        if namespace.preset is not None:
            backend_name, _, preset_name = str(namespace.preset).partition(cls.PRESET_SEPARATOR)
            settings = PresetCatalog.load(DetectorBackend(backend_name), preset_name)
        elif namespace.config is not None:
            settings = PresetCatalog.load_file(namespace.config)
        else:
            if namespace.backend is None:
                parser.error("--weights needs --backend.")
            settings = DetectorSettings(
                backend=namespace.backend,
                weights=str(namespace.weights),
                dataset_label_set=namespace.dataset_label_set,
            )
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
            nms_iou_threshold=post_processing.nms_iou_threshold
            if namespace.nms_iou_threshold is None
            else namespace.nms_iou_threshold,
        )
        return replace(
            settings,
            post_processing=post_processing,
            batch_size=settings.batch_size if namespace.batch_size is None else namespace.batch_size,
            device=settings.device if namespace.device is None else namespace.device,
            precision=settings.precision if namespace.precision is None else namespace.precision,
        )

    @staticmethod
    def _validate_output_names(image_paths: Sequence[Path]) -> None:
        stem_counts: Counter[str] = Counter(path.stem for path in image_paths)
        repeated_stems: list[str] = sorted(stem for stem, count in stem_counts.items() if count > 1)
        if repeated_stems:
            raise ValueError(f"images would overwrite each other's output, sharing the names {repeated_stems}.")

    @staticmethod
    def _documents(
        paths: Sequence[Path], batch: DetectionBatch, box_format: Box2DFormat | None
    ) -> list[dict[str, object]]:
        # Every field is converted and listed once for the whole mini-batch, then cut into the rows of each image.
        written_format: Box2DFormat = batch.box_format if box_format is None else box_format
        written: DetectionBatch = batch.with_box_format(written_format)
        columns: list[tuple[str, list[object]]] = [
            ("class_name", list(written.class_names)),
            ("class_index", written.class_indices.tolist()),
            ("category_id", written.category_ids.tolist()),
            ("confidence", written.confidences.tolist()),
            ("box", written.box_values.tolist()),
        ]
        offsets: list[int] = written.offsets.tolist()
        return [
            {
                "image": str(path),
                "width": image_size.width,
                "height": image_size.height,
                "label_set": written.label_set.name,
                "box_format": written_format.value,
                "detections": [
                    {name: values[row] for name, values in columns}
                    for row in range(offsets[position], offsets[position + 1])
                ],
            }
            for position, (path, image_size) in enumerate(zip(paths, written.image_sizes, strict=True))
        ]

    @staticmethod
    def _summary(path: Path, class_names: Sequence[str]) -> str:
        counts: Counter[str] = Counter(class_names)
        listed: str = ", ".join(f"{count} {name}" for name, count in counts.most_common())
        return f"{path}: {len(class_names)} detections{f' ({listed})' if listed else ''}\n"

    @classmethod
    def _write_presets(cls, output: TextIO) -> None:
        names: list[str] = [
            f"{backend.value}{cls.PRESET_SEPARATOR}{name}"
            for backend in DetectorBackend
            for name in PresetCatalog.names(backend)
        ]
        output.write("\n".join(names) + "\n")
