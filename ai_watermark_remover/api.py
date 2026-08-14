"""
Unified API Entry Point for AI-Watermark-Remover

Main developer-facing interface class.
"""

from typing import List, Tuple, Optional, Dict, Any
from ai_watermark_remover.core.metadata import MetadataScrubber
from ai_watermark_remover.core.visible import VisibleRemover
from ai_watermark_remover.core.invisible import InvisiblePerturber
from ai_watermark_remover.core.video import VideoProcessor
from ai_watermark_remover.core.text import TextSanitizer


class WatermarkRemover:
    """
    Unified AI Watermark Remover interface provided by White Way Web.
    Handles Images, Videos, Text, and Documents.
    """

    def __init__(self, use_gpu: bool = True):
        self.use_gpu = use_gpu
        self.visible_engine = VisibleRemover(use_gpu=use_gpu)
        self.metadata_engine = MetadataScrubber()
        self.invisible_engine = InvisiblePerturber()
        self.video_engine = VideoProcessor(visible_remover=self.visible_engine)
        self.text_engine = TextSanitizer()

    def remove_visible(
        self,
        input_path: str,
        output_path: str,
        manual_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        method: str = "auto",
        dilate_kernel: int = 7
    ) -> str:
        """Removes visible text, stamps, or logos from an image."""
        return self.visible_engine.process_image(
            input_path=input_path,
            output_path=output_path,
            manual_boxes=manual_boxes,
            method=method,
            dilate_kernel=dilate_kernel
        )

    def strip_metadata(
        self,
        input_path: str,
        output_path: str,
        preserve_icc: bool = True
    ) -> str:
        """Strips C2PA, EXIF, IPTC, and XMP metadata from an image."""
        return self.metadata_engine.strip_metadata(
            input_path=input_path,
            output_path=output_path,
            preserve_icc=preserve_icc
        )

    def perturb_invisible(
        self,
        input_path: str,
        output_path: str,
        method: str = "fft",
        intensity: float = 2.0
    ) -> str:
        """Applies spatial/frequency perturbations to break invisible digital watermarks (SynthID)."""
        return self.invisible_engine.perturb_image(
            input_path=input_path,
            output_path=output_path,
            method=method,
            intensity=intensity
        )

    def process_video(
        self,
        input_path: str,
        output_path: str,
        detection_skip: int = 5,
        dilate_kernel: int = 7,
        manual_boxes: Optional[List[Tuple[int, int, int, int]]] = None
    ) -> str:
        """Processes video files, removing watermarks across frames while preserving audio."""
        return self.video_engine.process_video(
            input_path=input_path,
            output_path=output_path,
            detection_skip=detection_skip,
            dilate_kernel=dilate_kernel,
            manual_boxes=manual_boxes
        )

    def clean_text(self, text: str, normalize_whitespace: bool = True) -> str:
        """
        Removes invisible Unicode steganography, zero-width tracking characters,
        bidi overrides, and exotic whitespace from AI-generated text.
        """
        cleaned, _ = self.text_engine.clean_text(text, normalize_whitespace=normalize_whitespace)
        return cleaned

    def clean_document(self, input_path: str, output_path: str) -> Dict[str, Any]:
        """
        Sanitizes text and document files (Markdown, Plain Text, DOCX, ODT, HTML, JSON).
        """
        return self.text_engine.clean_file(input_path, output_path)

    def inspect_text(self, text: str) -> Dict[str, Any]:
        """
        Inspects text for hidden Unicode watermarks, zero-width characters, and tracking tags.
        """
        return self.text_engine.inspect_text(text)

    def inspect(self, input_path: str) -> Dict[str, Any]:
        """Inspects media or text file metadata and indicators."""
        ext = input_path.lower().split(".")[-1]
        if ext in ("txt", "md", "markdown", "html", "htm", "json", "csv"):
            with open(input_path, "r", encoding="utf-8", errors="replace") as f:
                return self.text_engine.inspect_text(f.read())
        return self.metadata_engine.inspect_metadata(input_path)

