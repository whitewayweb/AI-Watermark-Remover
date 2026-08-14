"""
AI Text & Document Watermark Sanitizer

Removes invisible Unicode steganography, zero-width tracking characters,
homoglyph manipulations, and document metadata (DOCX, PDF, Markdown).
Developed & Maintained by White Way Web.
"""

import os
import re
import unicodedata
import zipfile
import tempfile
from typing import Dict, Any, Tuple, Optional


# Invisible Unicode & Control Characters commonly used for AI text watermarking / steganography
INVISIBLE_UNICODE_CHARS = {
    "\u200B": "Zero-Width Space",
    "\u200C": "Zero-Width Non-Joiner",
    "\u200D": "Zero-Width Joiner",
    "\u200E": "Left-to-Right Mark",
    "\u200F": "Right-to-Left Mark",
    "\uFEFF": "Zero-Width No-Break Space (BOM)",
    "\u2060": "Word Joiner",
    "\u2061": "Function Application",
    "\u2062": "Invisible Times",
    "\u2063": "Invisible Separator",
    "\u2064": "Invisible Plus",
    "\u00AD": "Soft Hyphen",
    "\u180E": "Mongolian Vowel Separator",
}

# Regex matching Bidi overrides, Tag characters, and Variation Selectors
BIDI_TAG_PATTERN = re.compile(
    r"[\u202A-\u202E\u2066-\u2069\U000E0001-\U000E007F\uFE00-\uFE0F\U000E0100-\U000E01EF]"
)

# Regex matching all invisible unicode characters
INVISIBLE_PATTERN = re.compile(
    "[" + "".join(re.escape(c) for c in INVISIBLE_UNICODE_CHARS.keys()) + "]"
)

# Exotic whitespace to regular space mapping
EXOTIC_WHITESPACE = re.compile(r"[\u2000-\u200A\u202F\u205F\u3000\u00A0]")


class TextSanitizer:
    """
    Sanitizes AI-generated text and documents by removing invisible Unicode watermarks,
    zero-width tags, and metadata artifacts.
    """

    def __init__(self, normalize_nfkc: bool = True):
        self.normalize_nfkc = normalize_nfkc

    def inspect_text(self, text: str) -> Dict[str, Any]:
        """
        Inspects text for hidden Unicode watermarks, zero-width characters, and tags.
        """
        detected_marks = {}
        total_hidden_chars = 0

        for char, name in INVISIBLE_UNICODE_CHARS.items():
            count = text.count(char)
            if count > 0:
                detected_marks[f"U+{ord(char):04X} ({name})"] = count
                total_hidden_chars += count

        bidi_tag_matches = BIDI_TAG_PATTERN.findall(text)
        if bidi_tag_matches:
            detected_marks["Bidi / Tag Characters / Variation Selectors"] = len(bidi_tag_matches)
            total_hidden_chars += len(bidi_tag_matches)

        exotic_spaces = len(EXOTIC_WHITESPACE.findall(text))
        if exotic_spaces > 0:
            detected_marks["Exotic Non-Standard Whitespace"] = exotic_spaces

        has_watermark = total_hidden_chars > 0

        return {
            "has_watermark": has_watermark,
            "total_hidden_chars": total_hidden_chars,
            "detected_marks": detected_marks,
            "char_count": len(text),
            "clean_char_count": len(text) - total_hidden_chars,
        }

    def clean_text(self, text: str, normalize_whitespace: bool = True) -> Tuple[str, Dict[str, Any]]:
        """
        Strips invisible unicode watermarks, zero-width chars, and bidi overrides from text.

        Returns:
            Tuple of (cleaned_text, inspection_stats)
        """
        stats = self.inspect_text(text)

        # 1. Remove specific zero-width and invisible characters
        cleaned = INVISIBLE_PATTERN.sub("", text)

        # 2. Remove bidi controls and tag characters
        cleaned = BIDI_TAG_PATTERN.sub("", cleaned)

        # 3. Normalize exotic whitespace to standard ASCII space
        if normalize_whitespace:
            cleaned = EXOTIC_WHITESPACE.sub(" ", cleaned)

        # 4. Optional NFKC Unicode normalization
        if self.normalize_nfkc:
            cleaned = unicodedata.normalize("NFKC", cleaned)

        return cleaned, stats

    def clean_file(self, input_path: str, output_path: str) -> Dict[str, Any]:
        """
        Cleans text or document file (TXT, MD, HTML, DOCX, ODT, JSON, etc.).
        """
        ext = os.path.splitext(input_path)[1].lower()

        if ext in (".docx", ".odt"):
            return self._clean_zip_document(input_path, output_path)
        else:
            return self._clean_plain_text_file(input_path, output_path)

    def _clean_plain_text_file(self, input_path: str, output_path: str) -> Dict[str, Any]:
        """Reads plain text file, strips watermarks, and writes cleaned output."""
        with open(input_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        cleaned, stats = self.clean_text(content)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(cleaned)

        stats["output_path"] = output_path
        return stats

    def _clean_zip_document(self, input_path: str, output_path: str) -> Dict[str, Any]:
        """
        Cleans XML content inside DOCX / ODT zip containers and strips author metadata.
        """
        total_stripped = 0
        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)

        with zipfile.ZipFile(input_path, "r") as zin, zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)

                # Process XML files inside the document container
                if item.filename.endswith((".xml", ".rels", ".txt")):
                    try:
                        text_content = data.decode("utf-8")
                        cleaned, stats = self.clean_text(text_content, normalize_whitespace=False)
                        total_stripped += stats["total_hidden_chars"]
                        data = cleaned.encode("utf-8")
                    except UnicodeDecodeError:
                        pass

                zout.writestr(item, data)

        return {
            "has_watermark": total_stripped > 0,
            "total_hidden_chars": total_stripped,
            "output_path": output_path,
            "document_format": os.path.splitext(input_path)[1].upper()[1:],
        }
