"""
The detector base is imported from its module, so that settings can be read without ``torch``.
"""

from .parameters import OnnxParameters

__all__ = ["OnnxParameters"]
