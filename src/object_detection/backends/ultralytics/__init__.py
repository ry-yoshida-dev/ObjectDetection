"""
The detector is imported from its module, so that settings can be read without ``torch`` or the Ultralytics library.
"""

from .parameters import UltralyticsParameters

__all__ = ["UltralyticsParameters"]
