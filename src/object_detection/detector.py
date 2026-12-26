from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from itertools import batched
from typing import ClassVar

import torch
from array_type import Int64Array
from license_kit import UseAssessment
from PIL import Image

from .images import ImageInput, RgbConversion
from .labels import LabelSet
from .options import DetectorBackend, PostProcessing
from .result import DetectionBatch, DetectionResult
from .settings import DetectorSettings
from .tensor_result import DetectionTensors


class ObjectDetector(ABC):
    """
    Common base of every closed-set object detector, independent of the inference runtime.

    Subclasses declare the ``BACKENDS`` they implement and the label set their outputs map onto. The base owns the
    settings, mini-batching, RGB conversion and the resolution of the classes to detect, so an unknown class name is
    rejected before any computation. How the model runs (PyTorch, ONNX Runtime, Triton) is up to each subclass.

    ``detect_images`` returns one NumPy ``DetectionBatch`` on the host, packed so that later steps (filtering,
    suppression, crops for a second stage, writing) run once over every image; ``detect_tensors`` takes image tensors
    and keeps the detections on the device as ``DetectionTensors``, for pipelines whose next stage runs on the same
    GPU.

    Attributes
    ----------
    settings : DetectorSettings
        Backend, weights, label set, post-processing, batching, device and precision.
    use_assessment : UseAssessment | None
        Assessment of the intended use the detector was built for, whose requirements (attribution, notices) the
        user must fulfil; None when no use policy was checked.
    """

    BACKENDS: ClassVar[frozenset[DetectorBackend]]

    def __init__(self, settings: DetectorSettings, *, use_assessment: UseAssessment | None = None) -> None:
        """
        Parameters
        ----------
        settings : DetectorSettings
            Backend, weights, label set, post-processing, batching, device and precision.
        use_assessment : UseAssessment | None
            Assessment of the intended use the detector was built for; None when no use policy was checked.

        Raises
        ------
        ValueError
            If the settings are for a backend this class does not implement.
        """
        if settings.backend not in self.BACKENDS:
            raise ValueError(
                f"{type(self).__name__} needs settings of {sorted(backend.value for backend in self.BACKENDS)}. "
                + f"got {settings.backend}"
            )
        self.settings: DetectorSettings = settings
        self.use_assessment: UseAssessment | None = use_assessment

    @property
    @abstractmethod
    def label_set(self) -> LabelSet:
        """
        Label set the classes of every detection belong to.

        Returns
        -------
        LabelSet
            The dataset label set of ``settings``, or the checkpoint's own classes.
        """

    @property
    def post_processing(self) -> PostProcessing:
        """
        Post-processing applied when a call gives none.

        Returns
        -------
        PostProcessing
            ``settings.post_processing``.
        """
        return self.settings.post_processing

    @abstractmethod
    def _detect_mini_batch(
        self, images: Sequence[Image.Image], post_processing: PostProcessing, class_indices: Int64Array | None
    ) -> DetectionBatch:
        """
        Detect objects in at most ``batch_size`` RGB images.

        Parameters
        ----------
        images : Sequence[Image.Image]
            RGB images of arbitrary sizes.
        post_processing : PostProcessing
            Post-processing to apply.
        class_indices : Int64Array | None
            Label set indices of ``post_processing.class_names``; None when it is empty, for every class.

        Returns
        -------
        DetectionBatch
            Detections of every image, in input order, each image's ordered by descending confidence.
        """

    @abstractmethod
    def _detect_tensor_mini_batch(
        self, images: Sequence[torch.Tensor], post_processing: PostProcessing, class_indices: Int64Array | None
    ) -> DetectionTensors:
        """
        Detect objects in at most ``batch_size`` image tensors, keeping the detections on the device.

        Parameters
        ----------
        images : Sequence[torch.Tensor]
            RGB ``uint8`` images of shape (3, H, W), of arbitrary sizes, on one device.
        post_processing : PostProcessing
            Post-processing to apply.
        class_indices : Int64Array | None
            Label set indices of ``post_processing.class_names``; None when it is empty, for every class.

        Returns
        -------
        DetectionTensors
            Detections of every image, in input order.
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
            If ``post_processing.class_names`` names a class the label set lacks.
        ValueError
            If the image has a high bit depth.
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
            If ``post_processing.class_names`` names a class the label set lacks.
        ValueError
            If ``images`` is empty or an image has a high bit depth.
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
            Input images of arbitrary sizes; consumed ``settings.batch_size`` at a time.
        post_processing : PostProcessing | None
            Post-processing of this call; None takes ``settings.post_processing``.

        Returns
        -------
        Iterator[DetectionBatch]
            One batch per mini-batch of at most ``settings.batch_size`` images, in input order.

        Raises
        ------
        KeyError
            If ``post_processing.class_names`` names a class the label set lacks; raised at the call. High-bit-depth
            images raise ``ValueError`` while iterating.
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
            If ``post_processing.class_names`` names a class the label set lacks; raised at the call. High-bit-depth
            images raise ``ValueError`` while iterating.
        """
        batches: Iterator[DetectionBatch] = self.iter_detect_batches(images, post_processing)
        return (result for batch in batches for result in batch)

    def detect_tensors(
        self, images: torch.Tensor | Sequence[torch.Tensor], post_processing: PostProcessing | None = None
    ) -> DetectionTensors:
        """
        Detect objects in image tensors, keeping images and detections on the device, e.g. video frames decoded on
        the GPU whose people are cropped for a pose model next.

        Images are processed on the device the model runs on (or, for ONNX Runtime and Triton, where they are), so no
        pixel goes through the host. Ranking, thresholding and box scaling run on the device without waiting for it;
        what still waits is listed in the README of ``tensor_result``. The detections equal those of
        ``detect_images`` on the same pixels: ``to_batch`` copies them to the host as a ``DetectionBatch``.

        Parameters
        ----------
        images : torch.Tensor | Sequence[torch.Tensor]
            RGB ``uint8`` images: one tensor of shape (B, 3, H, W), or a sequence of tensors of shape (3, H, W) and
            arbitrary sizes, all on one device.
        post_processing : PostProcessing | None
            Post-processing of this call; None takes ``settings.post_processing``.

        Returns
        -------
        DetectionTensors
            Detections of every image, in input order, on the device the graph returned its outputs on: the runtime
            device for PyTorch.

        Raises
        ------
        KeyError
            If ``post_processing.class_names`` names a class the label set lacks.
        ValueError
            If there is no image, or an image is not a ``uint8`` tensor of shape (3, H, W) on the device of the
            others.
        """
        tensors: list[torch.Tensor] = self._checked_tensors(images)
        options: PostProcessing = self.settings.post_processing if post_processing is None else post_processing
        class_indices: Int64Array | None = self.class_indices_of(options)
        return DetectionTensors.concatenate(
            [
                self._detect_tensor_mini_batch(mini_batch, options, class_indices)
                for mini_batch in batched(tensors, self.settings.batch_size)
            ]
        )

    def class_indices_of(self, post_processing: PostProcessing) -> Int64Array | None:
        """
        Label set indices of the classes a post-processing detects.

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
            If a class name matches no category of ``label_set``.
        """
        if not post_processing.class_names:
            return None
        return self.label_set.indices_of(post_processing.class_names)

    def _iter_mini_batches(
        self, images: Iterable[ImageInput], post_processing: PostProcessing, class_indices: Int64Array | None
    ) -> Iterator[DetectionBatch]:
        for mini_batch in batched(images, self.settings.batch_size):
            yield self._detect_mini_batch(
                [RgbConversion.convert(image) for image in mini_batch], post_processing, class_indices
            )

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
