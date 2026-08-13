"""
AI-Watermark-Remover Runnable Example Script by White Way Web

Creates synthetic sample images with visible watermarks and EXIF metadata,
then demonstrates running all 4 core engines on them.
"""

import os
import sys
import numpy as np
import cv2
from PIL import Image

# Ensure package is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ai_watermark_remover import WatermarkRemover


def generate_sample_watermarked_image(output_path: str):
    """Generates a sample image with a visible watermark and EXIF metadata tags."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    # 1. Create base background image (300x300 gradient)
    h, w = 300, 300
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(h):
        for j in range(w):
            img[i, j] = [(i * 255) // h, (j * 255) // w, 180]

    # 2. Draw visible corner watermark badge (Simulating AI watermark logo)
    cv2.rectangle(img, (180, 240), (290, 290), (30, 30, 30), -1)
    cv2.rectangle(img, (180, 240), (290, 290), (0, 200, 255), 2)
    cv2.putText(img, "AI WATERMARK", (188, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # 3. Save with EXIF metadata headers
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    exif = pil_img.getexif()
    exif[0x010e] = "Generated AI Test Asset with Provenance Credentials"  # ImageDescription
    exif[0x0131] = "White Way Web AI Engine v0.1"                          # Software
    
    pil_img.save(output_path, "JPEG", exif=exif)
    print(f"✓ Created sample watermarked image: {output_path}")


def main():
    print("==================================================")
    print(" AI-Watermark-Remover Examples (White Way Web)")
    print("==================================================\n")

    examples_dir = os.path.dirname(os.path.abspath(__file__))
    sample_input = os.path.join(examples_dir, "sample_images", "input_watermarked.jpg")
    output_dir = os.path.join(examples_dir, "output_results")

    # Step 1: Generate sample input image
    generate_sample_watermarked_image(sample_input)

    # Step 2: Initialize WatermarkRemover engine
    remover = WatermarkRemover(use_gpu=False)

    # Step 3: Inspect original metadata
    print("\n1. Inspecting Original File Metadata:")
    meta_info = remover.inspect(sample_input)
    print(f"   Has EXIF: {meta_info['has_exif']}")
    print(f"   EXIF Tags Count: {meta_info['raw_exif_count']}")

    # Step 4: Remove visible watermark badge
    print("\n2. Removing Visible Watermark Badge...")
    visible_output = os.path.join(output_dir, "1_visible_removed.jpg")
    remover.remove_visible(
        input_path=sample_input,
        output_path=visible_output,
        manual_boxes=[(180, 240, 290, 290)],
        method="opencv"
    )
    print(f"   ✓ Saved clean visible image to: {visible_output}")

    # Step 5: Strip metadata & C2PA headers
    print("\n3. Stripping Provenance & EXIF Metadata...")
    meta_output = os.path.join(output_dir, "2_metadata_stripped.jpg")
    remover.strip_metadata(
        input_path=sample_input,
        output_path=meta_output
    )
    scrubbed_info = remover.inspect(meta_output)
    print(f"   ✓ Metadata stripped! Has EXIF after: {scrubbed_info['has_exif']}")
    print(f"   ✓ Saved to: {meta_output}")

    # Step 6: Apply Invisible Digital Watermark Perturbation (FFT)
    print("\n4. Neutralizing Invisible Digital Watermark (SynthID / FFT)...")
    inv_output = os.path.join(output_dir, "3_invisible_perturbed.jpg")
    remover.perturb_invisible(
        input_path=sample_input,
        output_path=inv_output,
        method="fft",
        intensity=2.0
    )
    print(f"   ✓ Perturbation complete! Saved to: {inv_output}")

    print("\n==================================================")
    print(" All example pipelines executed successfully!")
    print(f" Results saved in: {output_dir}")
    print("==================================================")


if __name__ == "__main__":
    main()
