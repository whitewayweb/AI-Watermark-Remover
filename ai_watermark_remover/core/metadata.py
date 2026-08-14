"""
Metadata Scrubber Engine

Strips C2PA, EXIF, IPTC, XMP, and digital provenance metadata from image files.
"""

import os
from typing import Dict, Any, Union, Optional
from PIL import Image, ImageOps


class MetadataScrubber:
    """Handles identification and removal of metadata and C2PA provenance manifests."""

    @staticmethod
    def strip_metadata(
        input_path: str,
        output_path: str,
        preserve_icc: bool = True,
        preserve_orientation: bool = True
    ) -> str:
        """
        Removes all EXIF, IPTC, XMP, C2PA manifests, and tracking metadata from an image file.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        with Image.open(input_path) as img:
            if preserve_orientation:
                try:
                    img = ImageOps.exif_transpose(img)
                except Exception:
                    pass

            icc_profile = img.info.get("icc_profile") if preserve_icc else None

            # Create clean copy from raw pixel data, dropping info dict, EXIF, and embedded C2PA chunks
            clean_img = Image.new(img.mode, img.size)
            clean_img.paste(img)

            fmt = img.format if img.format else os.path.splitext(output_path)[1].lstrip(".").upper()
            if not fmt or fmt in ("JPEG", "JPG"):
                fmt = "JPEG"

            save_kwargs: Dict[str, Any] = {}
            if icc_profile and preserve_icc:
                save_kwargs["icc_profile"] = icc_profile

            if fmt == "JPEG":
                save_kwargs["quality"] = 95
                save_kwargs["optimize"] = True

            clean_img.save(output_path, format=fmt if fmt != "JPG" else "JPEG", **save_kwargs)

        return output_path

    @staticmethod
    def inspect_metadata(input_path: str) -> Dict[str, Any]:
        """
        Inspects an image file for metadata keys, EXIF attributes, and embedded C2PA manifests.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        info_summary: Dict[str, Any] = {
            "has_exif": False,
            "has_c2pa_manifest": False,
            "info_keys": [],
            "raw_exif_count": 0,
            "c2pa_binary_markers": 0
        }

        with Image.open(input_path) as img:
            info_summary["info_keys"] = list(img.info.keys())
            
            exif = img.getexif()
            if exif:
                info_summary["has_exif"] = True
                info_summary["raw_exif_count"] = len(exif)

            keys_lower = [str(k).lower() for k in img.info.keys()]
            if any("c2pa" in k or "provenance" in k or "xmp" in k for k in keys_lower):
                info_summary["has_c2pa_manifest"] = True

        # Scan raw binary stream for C2PA / JUMBF payload markers (e.g. OpenAI / Adobe Firefly)
        with open(input_path, "rb") as f:
            raw_bytes = f.read()
            c2pa_count = raw_bytes.count(b"c2pa") + raw_bytes.count(b"jumb")
            if c2pa_count > 0:
                info_summary["has_c2pa_manifest"] = True
                info_summary["c2pa_binary_markers"] = c2pa_count

        return info_summary
