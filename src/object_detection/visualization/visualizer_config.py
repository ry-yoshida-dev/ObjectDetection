from dataclasses import dataclass, field

from image_drawing.configs import DrawerConfig

from .style_config import DetectionStyleConfig
from .visualizer import DetectionVisualizer


@dataclass(frozen=True, kw_only=True)
class VisualizerConfig:
    """
    ``DetectionVisualizer`` in the shape of a configuration file section, built by any dataclass builder.

    Attributes
    ----------
    style : DetectionStyleConfig
        Appearance of the drawn detections; by default ``DetectionStyle()``.
    drawer : image_drawing.configs.DrawerConfig
        Rendering backend and its settings; by default ``PillowDrawer()``.
    """

    style: DetectionStyleConfig = field(default_factory=DetectionStyleConfig)
    drawer: DrawerConfig = field(default_factory=DrawerConfig)

    def build(self) -> DetectionVisualizer:
        """
        Build the visualizer of this configuration.

        Returns
        -------
        DetectionVisualizer
            Visualizer with the style and drawer of the configuration.
        """
        return DetectionVisualizer(self.style.to_style(), self.drawer.build())
