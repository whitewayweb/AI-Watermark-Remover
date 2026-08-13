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
        Removes all EXIF, IPTC, XMP, C2PA, and tracking metadata from an image file.

        Args:
            input_path: Path to the input image file.
            output_path: Path to write the scrubbed image.
            preserve_icc: Whether to preserve color profile (ICC profile). Default True.
            preserve_orientation: Whether to auto-rotate pixels based on orientation before stripping. Default True.

        Returns:
            Path to the saved scrubbed image.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        with Image.open(input_path) as img:
            # Optionally transpose image according to EXIF orientation tag before stripping
            if preserve_orientation:
                try:
                    img = ImageOps.exif_transpose(img)
                except Exception:
                    pass

            # Extract ICC profile if requested to maintain color fidelity
            icc_profile = img.info.get("icc_profile") if preserve_icc else None

            # Create clean pixel copy without info dictionary, EXIF, or C2PA chunks
            clean_img = img.copy()
            clean_img.info.clear()

            # Save clean image format
            fmt = img.format if img.format else os.path.splitext(output_path)[1].lstrip(".").upper()
            if not fmt or fmt == "JPEG":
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
        Inspects an image file for metadata keys, C2PA indicators, and EXIF attributes.

        Args:
            input_path: Path to the image file.

        Returns:
            Dictionary summarizing found metadata keys and C2PA markers.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        info_summary: Dict[str, Any] = {
            "has_exif": False,
            "has_c2pa_manifest": False,
            "info_keys": [],
            "raw_exif_count": 0,
        }

        with Image.open(input_path) as img:
            info_summary["info_keys"] = list(img.info.keys())
            
            # Check EXIF
            exif = img.getexif()
            if exif:
                info_summary["has_exif"] = True
                info_summary["raw_exif_count"] = len(exif)

            # Check C2PA or XMP markers in info
            keys_lower = [k.lower() for k in img.info.keys()]
            if any("c2pa" in k or "provenance" in k or "xmp" in k for k in keys_lower):
                info_summary["has_c2pa_manifest"] = True

        return info_summary
