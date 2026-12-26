from dataclasses import dataclass
from pathlib import Path
from typing import cast

from hugging_face_account import HubSettings, PretrainedKeywords
from transformers import AutoImageProcessor, AutoModelForObjectDetection, PreTrainedConfig, PreTrainedModel

from .image_processor import DetectionImageProcessor


@dataclass(frozen=True)
class CheckpointSource:
    """
    Where a checkpoint's configuration, processor and weights are loaded from, with the Hub access of every call.

    The token, cache directory and offline mode come from ``hugging_face_account.HubSettings`` and are passed to each
    ``from_pretrained`` call, so nothing depends on ``HF_TOKEN``, ``HF_HUB_CACHE`` or ``HF_HUB_OFFLINE``. Offline, a
    repository id is replaced by its snapshot folder in the cache, so ``transformers`` sends no request at all.

    Attributes
    ----------
    location : str
        Hub repository id, or local directory, passed to ``from_pretrained``.
    revision : str | None
        Branch, tag or commit of the repository; None for ``main``. Ignored for local directories.
    keywords : PretrainedKeywords
        Token, cache directory and offline mode of every call.
    """

    location: str
    revision: str | None
    keywords: PretrainedKeywords

    @classmethod
    def of(cls, weights_path: str, revision: str | None, hub_settings: HubSettings) -> "CheckpointSource":
        """
        Resolve a checkpoint named by a settings file.

        Parameters
        ----------
        weights_path : str
            Hub repository id or local directory; an existing directory is read without touching the Hub, nor
            resolving a token.
        revision : str | None
            Branch, tag or commit of the repository; None for ``main``.
        hub_settings : HubSettings
            Token, cache directory and offline mode.

        Returns
        -------
        CheckpointSource
            Source of the checkpoint.

        Raises
        ------
        hugging_face_account.SnapshotNotCachedError
            If the settings are offline and the revision is not completely in the cache.
        hugging_face_account.UnsupportedEndpointError
            If ``hub_settings`` names an endpoint other than the one of ``HF_ENDPOINT``, which ``transformers`` uses.
        """
        if Path(weights_path).is_dir():
            return cls.local(Path(weights_path))
        return cls(
            location=hub_settings.pretrained_location(weights_path, revision=revision),
            revision=revision,
            keywords=hub_settings.pretrained_keywords(),
        )

    @classmethod
    def local(cls, directory: Path) -> "CheckpointSource":
        """
        Read a checkpoint or export directory on disk, without any request.

        Parameters
        ----------
        directory : Path
            Directory holding ``config.json`` and ``preprocessor_config.json``, and the weights if they are loaded.

        Returns
        -------
        CheckpointSource
            Source reading only local files.
        """
        return cls(
            location=str(directory),
            revision=None,
            keywords=PretrainedKeywords(token=False, cache_dir=None, local_files_only=True),
        )

    def config_values(self) -> dict[str, object]:
        """
        Read ``config.json`` without loading weights.

        Returns
        -------
        dict[str, object]
            Fields of the configuration.

        Raises
        ------
        OSError
            If the configuration cannot be found.
        """
        values: dict[str, object] = PreTrainedConfig.get_config_dict(
            self.location, revision=self.revision, **self.keywords
        )[0]
        return values

    def load_processor(self) -> DetectionImageProcessor:
        """
        Load the image processor.

        Returns
        -------
        DetectionImageProcessor
            Processor of ``preprocessor_config.json``.

        Raises
        ------
        OSError
            If the processor configuration cannot be found.
        """
        return cast(
            DetectionImageProcessor,
            AutoImageProcessor.from_pretrained(self.location, revision=self.revision, **self.keywords),
        )

    def load_model(self) -> PreTrainedModel:
        """
        Load the weights, from safetensors only, since pickled weights can run code.

        Returns
        -------
        PreTrainedModel
            Object detection model on the CPU, in float32.

        Raises
        ------
        OSError
            If the checkpoint cannot be found or has no safetensors weights.
        """
        return cast(
            PreTrainedModel,
            AutoModelForObjectDetection.from_pretrained(
                self.location, revision=self.revision, use_safetensors=True, **self.keywords
            ),
        )
