from dataclasses import dataclass, field

from image_drawing import DrawerConfig

from .style import DetectionStyle
from .visualizer import DetectionVisualizer


@dataclass(frozen=True, kw_only=True)
class VisualizerConfig:
    """
    ``DetectionVisualizer`` in the shape of a configuration file section, built by any dataclass builder.

    Attributes
    ----------
    style : DetectionStyle
        Appearance of the drawn detections; by default ``DetectionStyle()``.
    drawer : image_drawing.DrawerConfig
        Rendering backend and its settings; by default ``PillowDrawer()``.
    """

    style: DetectionStyle = field(default_factory=DetectionStyle)
    drawer: DrawerConfig = field(default_factory=DrawerConfig)

    def build(self) -> DetectionVisualizer:
        """
        Build the visualizer of this configuration.

        Returns
        -------
        DetectionVisualizer
            Visualizer with the style and drawer of the configuration.
        """
        return DetectionVisualizer(self.style, self.drawer.build())
