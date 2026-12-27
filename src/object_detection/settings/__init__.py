"""
The settings of a detector are imported from their modules, so that ``PostProcessing`` can be used without ``torch``.
"""

from .post_processing import PostProcessing

__all__ = ["PostProcessing"]
