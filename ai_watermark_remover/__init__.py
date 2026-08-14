"""
AI-Watermark-Remover: Open-source AI watermark removal and metadata scrubbing library by White Way Web.
"""

from ai_watermark_remover.api import WatermarkRemover
from ai_watermark_remover.core.metadata import MetadataScrubber
from ai_watermark_remover.core.visible import VisibleRemover
from ai_watermark_remover.core.invisible import InvisiblePerturber
from ai_watermark_remover.core.video import VideoProcessor
from ai_watermark_remover.core.text import TextSanitizer

__version__ = "0.1.0"
__author__ = "White Way Web"

__all__ = [
    "WatermarkRemover",
    "MetadataScrubber",
    "VisibleRemover",
    "InvisiblePerturber",
    "VideoProcessor",
    "TextSanitizer",
    "__version__",
    "__author__",
]
