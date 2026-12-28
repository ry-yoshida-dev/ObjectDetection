from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import batched

import torch
from array_type import Int64Array
from image_container import HighBitDepth, ImageInput, PILImageContainer
from image_tools import ImageSize
from license_kit import LicenseExpression
from PIL import Image

from ..classes import ClassSet
from ..results.arrays import DetectionBatch, DetectionResult
from ..results.tensors import PaddedDetectionTensors
from ..settings.detector import DetectorSettings
from ..settings.post_processing import PostProcessing
from .unusable_image_error import UnusableImageError


@dataclass(frozen=True, eq=False, kw_only=True)
class ObjectDetector(ABC):
    """
    A loaded detector, which callers give images and get detections from, whatever its backend.

    The detector of each backend implements ``_detect_mini_batch``: preparing the images, running the model and turning
    its outputs into detections. The base owns what they share: mini-batching, RGB conversion and the resolution of the
    classes to detect, so an unknown class name is rejected before any computation.

    ``detect_images`` returns one NumPy ``DetectionBatch`` on the host, packed so that later steps (filtering,
    suppression, crops for a second stage, writing) run once over every image; ``detect_tensors`` takes image tensors
    and keeps the detections on the device as ``PaddedDetectionTensors``, for pipelines whose next stage runs on the
    same GPU.

    Attributes
    ----------
    settings : DetectorSettings
        Settings the detector was loaded with.
    class_set : ClassSet
        Class set the classes of every detection belong to: that of the dataset the settings name, else the model's own.
    license : LicenseExpression
        License of the weights with the terms of their training datasets, for an export those of the weights it was made
        from; ``license_kit.UseAssessment.of`` gives what a use of them requires.

    Raises
    ------
    KeyError
        If ``settings.post_processing`` names a class the class set lacks.
    """

    settings: DetectorSettings
    class_set: ClassSet
    license: LicenseExpression

    def __post_init__(self) -> None:
        self.class_indices_of(self.settings.post_processing)

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """
        Device the images are prepared on, where ``detect_tensors`` takes tensors without copying them first.

        Returns
        -------
        torch.device
            Device of the model, or the CPU when what runs the model takes images from the host only.
        """

    @abstractmethod
    def _detect_mini_batch(
        self,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> PaddedDetectionTensors:
        """
        Detect objects in at most ``batch_size`` images, leaving the detections on the device of the model outputs.

        Parameters
        ----------
        images : Sequence[Image.Image] | Sequence[torch.Tensor]
            RGB PIL images, or RGB ``uint8`` tensors of shape (3, H, W) on one device, of arbitrary sizes.
        image_sizes : Sequence[ImageSize]
            Size of each image, in whose pixels the boxes are given.
        post_processing : PostProcessing
            Post-processing to apply.
        class_indices : Int64Array | None
            Class set indices of ``post_processing.class_names``; None when it is empty, for every class.

        Returns
        -------
        PaddedDetectionTensors
            Detections of every image, in input order, the valid rows of each by descending confidence.
        """

    def detect(self, image: ImageInput, post_processing: PostProcessing | None = None) -> DetectionResult:
        """
        Detect objects in a single image.

        Parameters
        ----------
        image : ImageInput
            Input image.
        post_processing : PostProcessing | None
            Post-processing of this call; None takes ``settings.post_processing``.

        Returns
        -------
        DetectionResult
            Detections ordered by descending confidence.

        Raises
        ------
        KeyError
            If ``post_processing.class_names`` names a class the class set lacks.
        ValueError
            If the image has a high bit depth, or is too elongated for the model (``UnusableImageError``).
        """
        return self.detect_images([image], post_processing)[0]

    def detect_images(
        self, images: Sequence[ImageInput], post_processing: PostProcessing | None = None
    ) -> DetectionBatch:
        """
        Detect objects in many images, processed in mini-batches, into one batch of detections.

        Parameters
        ----------
        images : Sequence[ImageInput]
            Input images of arbitrary sizes.
        post_processing : PostProcessing | None
            Post-processing of this call; None takes ``settings.post_processing``.

        Returns
        -------
        DetectionBatch
            Detections of every image, in input order; ``batch[i]`` is the ``DetectionResult`` of image ``i``.

        Raises
        ------
        KeyError
            If ``post_processing.class_names`` names a class the class set lacks.
        ValueError
            If ``images`` is empty, or an image has a high bit depth or is too elongated for the model
            (``UnusableImageError``).
        """
        if not images:
            raise ValueError("images must contain at least one image.")
        return DetectionBatch.concatenate(list(self.iter_detect_batches(images, post_processing)))

    def iter_detect_batches(
        self, images: Iterable[ImageInput], post_processing: PostProcessing | None = None
    ) -> Iterator[DetectionBatch]:
        """
        Detect objects in a stream of images, e.g. video frames, yielding the batch of each mini-batch as it is done.

        Parameters
        ----------
        images : Iterable[ImageInput]
            Input images of arbitrary sizes; consumed ``settings.execution.batch_size`` at a time.
        post_processing : PostProcessing | None
            Post-processing of this call; None takes ``settings.post_processing``.

        Returns
        -------
        Iterator[DetectionBatch]
            One batch per mini-batch of at most ``settings.execution.batch_size`` images, in input order.

        Raises
        ------
        KeyError
            If ``post_processing.class_names`` names a class the class set lacks; raised at the call. High-bit-depth
            images raise ``ValueError`` while iterating, those too elongated for the model ``UnusableImageError``.
        """
        options: PostProcessing = self.settings.post_processing if post_processing is None else post_processing
        return self._iter_mini_batches(images, options, self.class_indices_of(options))

    def iter_detect_images(
        self, images: Iterable[ImageInput], post_processing: PostProcessing | None = None
    ) -> Iterator[DetectionResult]:
        """
        Detect objects in a stream of images, yielding the result of each image; ``iter_detect_batches`` yields the
        mini-batches whole.

        Parameters
        ----------
        images : Iterable[ImageInput]
            Input images of arbitrary sizes; consumed one mini-batch at a time.
        post_processing : PostProcessing | None
            Post-processing of this call; None takes ``settings.post_processing``.

        Returns
        -------
        Iterator[DetectionResult]
            One result per image, in input order.

        Raises
        ------
        KeyError
            If ``post_processing.class_names`` names a class the class set lacks; raised at the call. High-bit-depth
            images raise ``ValueError`` while iterating, those too elongated for the model ``UnusableImageError``.
        """
        batches: Iterator[DetectionBatch] = self.iter_detect_batches(images, post_processing)
        return (result for batch in batches for result in batch)

    def detect_tensors(
        self, images: torch.Tensor | Sequence[torch.Tensor], post_processing: PostProcessing | None = None
    ) -> PaddedDetectionTensors:
        """
        Detect objects in image tensors, keeping images and detections on the device, e.g. video frames decoded on
        the GPU whose people are cropped for a pose model next.

        Images are prepared on ``device``, so no pixel goes through the host unless that is the CPU. The README of
        ``results/tensors`` lists what waits for the device. The detections equal those of ``detect_images`` on the same
        pixels: ``to_batch`` copies them to the host as a ``DetectionBatch``.

        Parameters
        ----------
        images : torch.Tensor | Sequence[torch.Tensor]
            RGB ``uint8`` images: one tensor of shape (B, 3, H, W), or a sequence of tensors of shape (3, H, W) and
            arbitrary sizes, all on one device.
        post_processing : PostProcessing | None
            Post-processing of this call; None takes ``settings.post_processing``.

        Returns
        -------
        PaddedDetectionTensors
            Detections of every image, in input order, on the device the model returned its outputs on: the runtime
            device for PyTorch.

        Raises
        ------
        KeyError
            If ``post_processing.class_names`` names a class the class set lacks.
        ValueError
            If there is no image, or an image is not a ``uint8`` tensor of shape (3, H, W) on the device of the
            others, or is too elongated for the model (``UnusableImageError``).
        """
        tensors: list[torch.Tensor] = self._checked_tensors(images)
        options: PostProcessing = self.settings.post_processing if post_processing is None else post_processing
        class_indices: Int64Array | None = self.class_indices_of(options)
        return PaddedDetectionTensors.concatenate(
            [
                self._detect_from(
                    first,
                    mini_batch,
                    [ImageSize(width=tensor.shape[2], height=tensor.shape[1]) for tensor in mini_batch],
                    options,
                    class_indices,
                )
                for first, mini_batch in self._mini_batches(tensors)
            ]
        )

    def class_indices_of(self, post_processing: PostProcessing) -> Int64Array | None:
        """
        Class set indices of the classes a post-processing detects.

        Parameters
        ----------
        post_processing : PostProcessing
            Post-processing whose ``class_names`` are resolved.

        Returns
        -------
        Int64Array | None
            Index of each class name, shape (N,); None when every class is detected.

        Raises
        ------
        KeyError
            If a class name matches no class of ``class_set``.
        """
        if not post_processing.class_names:
            return None
        return self.class_set.indices_of(post_processing.class_names)

    def _iter_mini_batches(
        self, images: Iterable[ImageInput], post_processing: PostProcessing, class_indices: Int64Array | None
    ) -> Iterator[DetectionBatch]:
        for first, mini_batch in self._mini_batches(images):
            rgb_images: list[Image.Image] = [
                PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.RAISE).value for image in mini_batch
            ]
            image_sizes: list[ImageSize] = [ImageSize.from_image(image) for image in rgb_images]
            yield self._detect_from(first, rgb_images, image_sizes, post_processing, class_indices).to_batch()

    def _mini_batches[ImageT](self, images: Iterable[ImageT]) -> Iterator[tuple[int, tuple[ImageT, ...]]]:
        """
        Cut images into mini-batches, each with the position of its first image.
        """
        batch_size: int = self.settings.execution.batch_size
        return ((index * batch_size, mini_batch) for index, mini_batch in enumerate(batched(images, batch_size)))

    def _detect_from(
        self,
        first: int,
        images: Sequence[Image.Image] | Sequence[torch.Tensor],
        image_sizes: Sequence[ImageSize],
        post_processing: PostProcessing,
        class_indices: Int64Array | None,
    ) -> PaddedDetectionTensors:
        """
        Run ``_detect_mini_batch``, telling unusable images by their positions among all images, not in the mini-batch.
        """
        try:
            return self._detect_mini_batch(images, image_sizes, post_processing, class_indices)
        except UnusableImageError as error:
            raise UnusableImageError(str(error), tuple(first + position for position in error.positions)) from error

    @staticmethod
    def _checked_tensors(images: torch.Tensor | Sequence[torch.Tensor]) -> list[torch.Tensor]:
        if isinstance(images, torch.Tensor) and images.ndim != 4:
            raise ValueError(f"a batch tensor must have shape (B, 3, H, W). got {tuple(images.shape)}")
        tensors: list[torch.Tensor] = list(images.unbind(0)) if isinstance(images, torch.Tensor) else list(images)
        if not tensors:
            raise ValueError("images must contain at least one image.")
        device: torch.device = tensors[0].device
        for tensor in tensors:
            if tensor.ndim != 3 or tensor.shape[0] != 3 or tensor.shape[1] == 0 or tensor.shape[2] == 0:
                raise ValueError(f"images must have shape (3, H, W) with H, W > 0. got {tuple(tensor.shape)}")
            if tensor.dtype != torch.uint8:
                raise ValueError(f"images must be uint8 RGB. got {tensor.dtype}")
            if tensor.device != device:
                raise ValueError(f"images must share one device. got {device} and {tensor.device}")
        return tensors
