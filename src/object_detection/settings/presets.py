"""The packaged presets, each naming weights with the settings it runs with."""

from dictconfig_handler import PresetCatalog

from .detector import DetectorSettings

DETECTOR_PRESETS: PresetCatalog[DetectorSettings] = PresetCatalog(
    DetectorSettings, package="object_detection", section="detector"
)
"""
The YAML presets under ``config``, by ``<backend>/<family>/<name>``.

``DetectorLoader.load(DETECTOR_PRESETS.load("detr/d_fine/medium_coco"))`` is the shortest way to a detector, and
``load_file`` reads an edited copy of a preset.
"""
