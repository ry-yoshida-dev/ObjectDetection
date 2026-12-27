"""
The detector is imported from its module, so that settings can be read without ``torch``.
"""

from .parameters import YoloxParameters

__all__ = ["YoloxParameters"]
