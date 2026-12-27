from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from hugging_face_account import PretrainedKeywords
from license_kit import UseAssessment
from model_downloader import DownloadedModel, ModelDownloader
from transformers import AutoImageProcessor, AutoModelForObjectDetection, PreTrainedConfig, PreTrainedModel
from transformers.image_processing_utils import BaseImageProcessor

from ....weights import DETECTION_WEIGHTS
from ..parameters import DetrParameters

if TYPE_CHECKING:
    from ....settings import DetectorSettings


@dataclass(frozen=True, kw_only=True)
class DetrCheckpointSource:
    """
    Where a checkpoint loads from once its intended use has been checked, with every argument of the
    ``from_pretrained`` calls.

    The token, cache directory and offline mode come from the ``HubSettings`` of the downloader, so nothing depends on
    ``HF_TOKEN``, ``HF_HUB_CACHE`` or ``HF_HUB_OFFLINE``.

    Attributes
    ----------
    keywords : PretrainedKeywords
        Location, revision, token, cache directory and offline mode of every call.
    use_assessment : UseAssessment | None
        Assessment of the intended use, or None when the downloader has no use policy.
    """

    keywords: PretrainedKeywords
    use_assessment: UseAssessment | None

    @classmethod
    def resolve(
        cls, settings: "DetectorSettings", parameters: DetrParameters, model_downloader: ModelDownloader
    ) -> "DetrCheckpointSource":
        """
        Check the intended use of the checkpoint of PyTorch settings, then find where it loads from.

        A checkpoint of ``DETECTION_WEIGHTS``, named by catalog name or repository id, is downloaded at its pinned
        revision and verified against its digests, and loads from its snapshot folder without any request. Any other
        ``weights``, a local directory or a Hub repository at ``parameters.revision``, is assessed before anything
        is fetched, against ``weights_license`` or ``license_kit.UNDECLARED_LICENSE`` when it is None.

        Parameters
        ----------
        settings : DetectorSettings
            Settings naming the checkpoint.
        parameters : DetrParameters
            Parameters of the settings, giving the revision of a Hub repository.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        DetrCheckpointSource
            The checkpoint to load.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        hugging_face_account.SnapshotNotCachedError
            If the Hub settings are offline and a repository the catalog does not declare is not in the cache.
        file_downloader.DownloadError
            If a file of a catalog checkpoint cannot be downloaded or does not match its digest.
        """
        if settings.is_catalog_weights:
            model: DownloadedModel = model_downloader.resolve(DETECTION_WEIGHTS, settings.weights)
            return cls(
                keywords=model_downloader.hub_settings.pretrained_keywords(str(model.directory)),
                use_assessment=model.assessment,
            )
        use_assessment: UseAssessment | None = model_downloader.assess(
            DETECTION_WEIGHTS, settings.weights, licensing=settings.weights_license
        )
        return cls(
            keywords=model_downloader.hub_settings.pretrained_keywords(settings.weights, revision=parameters.revision),
            use_assessment=use_assessment,
        )

    @property
    def location(self) -> str:
        """
        Where the checkpoint loads from, for messages.

        Returns
        -------
        str
            Hub repository id or local directory.
        """
        return self.keywords["pretrained_model_name_or_path"]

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
        values: dict[str, object] = PreTrainedConfig.get_config_dict(**self.keywords)[0]
        return values

    def load_processor(self) -> BaseImageProcessor:
        """
        Load the image processor.

        Returns
        -------
        BaseImageProcessor
            Processor of ``preprocessor_config.json``.

        Raises
        ------
        OSError
            If the processor configuration cannot be found.
        """
        return cast(BaseImageProcessor, AutoImageProcessor.from_pretrained(**self.keywords))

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
        return cast(PreTrainedModel, AutoModelForObjectDetection.from_pretrained(use_safetensors=True, **self.keywords))
