from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dictconfig_handler import DictConfigHandler
from hugging_face_account import Credential, HubConfig
from license_kit import UsePolicyConfig
from omegaconf import DictConfig, OmegaConf

from .licensing import CheckpointLicensing
from .settings import DetectorSettings
from .visualization import VisualizerConfig

if TYPE_CHECKING:
    from .detector import ObjectDetector
    from .visualization import DetectionVisualizer


@dataclass(frozen=True, kw_only=True)
class DetectionConfig:
    """
    Everything a configuration file states about a detector: the detector itself, Hub access, the intended use and
    the drawing of results, each in its own section.

    Every section maps one-to-one onto the fields of its dataclass (enums by value, nested dataclasses as nested
    sections), as in the presets, so a Hydra config chooses a preset in its defaults list and overrides any field
    from the command line. ``from_config`` builds each section with ``DictConfigHandler``; only ``detector`` is
    required.

    Attributes
    ----------
    detector : DetectorSettings
        Backend, weights, label set, post-processing, batching and runtime: the ``detector`` section of a preset.
    hub : HubConfig
        Token source, endpoint, cache directory and offline mode of every download; never a token.
    use_policy : UsePolicyConfig | None
        Intended use checked against the checkpoint's licensing before anything is downloaded; None checks nothing.
    visualizer : VisualizerConfig
        Style and drawing backend of ``build_visualizer``.
    """

    detector: DetectorSettings
    hub: HubConfig = field(default_factory=HubConfig)
    use_policy: UsePolicyConfig | None = None
    visualizer: VisualizerConfig = field(default_factory=VisualizerConfig)

    @classmethod
    def from_config(
        cls,
        cfg: DictConfig,
        *,
        detector_key: str = "detector",
        hub_key: str = "hub",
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
        hub_key : str
            Key of the ``HubConfig`` section; absent or ``null`` takes the defaults.
        use_policy_key : str
            Key of the ``UsePolicyConfig`` section; absent or ``null`` checks no use.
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
        # A use policy has no defaults to build from, so an absent section means that no use is checked.
        is_use_checked: bool = OmegaConf.select(cfg, use_policy_key) is not None
        return cls(
            detector=handler.build_dataclass(DetectorSettings, key=detector_key),
            hub=handler.build_dataclass(HubConfig, key=hub_key, is_empty_allowed=True),
            use_policy=handler.build_dataclass(UsePolicyConfig, key=use_policy_key) if is_use_checked else None,
            visualizer=handler.build_dataclass(VisualizerConfig, key=visualizer_key, is_empty_allowed=True),
        )

    def build(
        self, *, credential: Credential | None = None, licensing: CheckpointLicensing | None = None
    ) -> "ObjectDetector":
        """
        Load the detector, after checking the use policy, as ``DetectorSettings.build`` does.

        Parameters
        ----------
        credential : Credential | None
            Credential replacing the configured token source, e.g. ``GivenCredential`` with a token from the
            program's secret storage; None takes ``hub.credential``.
        licensing : CheckpointLicensing | None
            Licensing of a checkpoint the catalog does not know; None looks it up in ``CheckpointCatalog``.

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
        return self.detector.build(
            hub_settings=self.hub.to_settings(credential),
            use_policy=None if self.use_policy is None else self.use_policy.to_policy(),
            licensing=licensing,
        )

    def build_visualizer(self) -> "DetectionVisualizer":
        """
        Build the visualizer of the ``visualizer`` section.

        Returns
        -------
        DetectionVisualizer
            Visualizer drawing results in the configured style.
        """
        return self.visualizer.build()
