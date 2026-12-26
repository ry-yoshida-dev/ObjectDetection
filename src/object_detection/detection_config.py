from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from dictconfig_handler import DictConfigHandler
from license_kit import UsePolicy
from model_downloader import ModelDownloader
from omegaconf import DictConfig, OmegaConf

from .settings import DetectorSettings
from .visualization import VisualizerConfig

if TYPE_CHECKING:
    from .detector import ObjectDetector
    from .visualization import DetectionVisualizer


@dataclass(frozen=True, kw_only=True)
class DetectionConfig:
    """
    Everything a configuration file states about a detector: the detector itself, the downloader of its weights with
    its Hub access and intended use, and the drawing of results, each in its own section.

    Every section maps one-to-one onto the fields of its dataclass (enums by value, nested dataclasses as nested
    sections), as in the presets, so a Hydra config chooses a preset in its defaults list and overrides any field
    from the command line, e.g. ``model_downloader.hub_settings.is_offline=true``. ``from_config`` builds each section
    with ``DictConfigHandler``; only ``detector`` is required.

    Attributes
    ----------
    detector : DetectorSettings
        Backend, weights, label set, post-processing, batching and runtime: the ``detector`` section of a preset.
    model_downloader : ModelDownloader
        Downloader of the weights: its ``hub_settings`` (token source, endpoint, cache directory and offline mode,
        never a token) and the use policy checked against the licensing of the weights before anything is downloaded.
    visualizer : VisualizerConfig
        Style and drawing backend of ``build_visualizer``.
    """

    detector: DetectorSettings
    model_downloader: ModelDownloader = field(default_factory=ModelDownloader)
    visualizer: VisualizerConfig = field(default_factory=VisualizerConfig)

    @classmethod
    def from_config(
        cls,
        cfg: DictConfig,
        *,
        detector_key: str = "detector",
        model_downloader_key: str = "model_downloader",
        use_policy_key: str = "use_policy",
        visualizer_key: str = "visualizer",
    ) -> "DetectionConfig":
        """
        Build the configuration from the sections of a config, e.g. the one Hydra composed.

        Parameters
        ----------
        cfg : DictConfig
            Config holding the sections, such as the ``cfg`` of a ``@hydra.main`` function.
        detector_key : str
            Dot-separated key of the ``DetectorSettings`` section, which must be present.
        model_downloader_key : str
            Key of the ``ModelDownloader`` section, holding ``hub_settings``; absent or ``null`` takes the defaults.
        use_policy_key : str
            Key of the ``license_kit.UsePolicy`` section, the downloader's use policy; absent or ``null`` checks no
            use.
        visualizer_key : str
            Key of the ``VisualizerConfig`` section; absent or ``null`` takes the defaults.

        Returns
        -------
        DetectionConfig
            The configuration.

        Raises
        ------
        KeyError
            If the detector section is missing.
        TypeError
            If a section is not a mapping, or a field has a value of another type.
        ValueError
            If a section has an unknown or missing field, or an invalid value.
        """
        handler: DictConfigHandler = DictConfigHandler(cfg=cfg)
        model_downloader: ModelDownloader = handler.build_dataclass(
            ModelDownloader, key=model_downloader_key, is_empty_allowed=True
        )
        if OmegaConf.select(cfg, use_policy_key) is not None:
            # A dataclass builder does not build an optional nested section, so the policy has a section of its own.
            model_downloader = replace(
                model_downloader, use_policy=handler.build_dataclass(UsePolicy, key=use_policy_key)
            )
        return cls(
            detector=handler.build_dataclass(DetectorSettings, key=detector_key),
            model_downloader=model_downloader,
            visualizer=handler.build_dataclass(VisualizerConfig, key=visualizer_key, is_empty_allowed=True),
        )

    def build(self) -> "ObjectDetector":
        """
        Load the detector with the downloader, after checking the use policy, as ``DetectorSettings.build`` does.

        A token the program holds replaces the configured token source through ``HubSettings.with_token``: replace
        ``model_downloader`` by a downloader whose ``hub_settings`` carry the token.

        Returns
        -------
        ObjectDetector
            Loaded detector.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the checkpoint does not match the settings.
        OSError
            If the checkpoint cannot be found or has no safetensors weights.
        """
        return self.detector.build(self.model_downloader)

    def build_visualizer(self) -> "DetectionVisualizer":
        """
        Build the visualizer of the ``visualizer`` section.

        Returns
        -------
        DetectionVisualizer
            Visualizer drawing results in the configured style.
        """
        return self.visualizer.build()
