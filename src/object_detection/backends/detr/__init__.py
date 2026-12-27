"""
The detector and exporter are imported from their modules, so that settings can be read without ``torch``.
"""

from .family import DetrFamily
from .parameters import DetrParameters

__all__ = ["DetrFamily", "DetrParameters"]
