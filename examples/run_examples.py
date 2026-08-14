"""
AI-Watermark-Remover Runnable Example Script by White Way Web

Demonstrates all core engines on authentic, real-world online AI assets:
1. Genuine OpenAI Sora video frame with visible watermark badge (LaMA Neural Inpainting)
2. Genuine OpenAI DALL-E 3 image with 106 signed C2PA provenance chunks (Metadata Scrubber)
3. Genuine AI-generated text with hidden Unicode steganography tags (Text Sanitizer)
"""

import os
import sys

# Ensure package is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ai_watermark_remover import WatermarkRemover


def main():
    print("==========================================================")
    print(" AI-Watermark-Remover Real-World Examples (White Way Web)")
    print("==========================================================\n")

    examples_dir = os.path.dirname(os.path.abspath(__file__))
    sample_dir = os.path.join(examples_dir, "sample_images")
    output_dir = os.path.join(examples_dir, "output_results")
    os.makedirs(output_dir, exist_ok=True)

    remover = WatermarkRemover(use_gpu=False)

    # 1. Real Sora Video Frame Visible Watermark Removal (LaMA Deep Neural Network)
    sora_input = os.path.join(sample_dir, "sample_real_video_watermark.jpg")
    sora_output = os.path.join(output_dir, "1_clean_sora_lama.png")
    print("1. Removing Real Sora AI Watermark (LaMA Deep Neural Network)...")
    remover.remove_visible(
        input_path=sora_input,
        output_path=sora_output,
        manual_boxes=[(25, 45, 240, 150)],
        method="lama"
    )
    print(f"   ✓ High-fidelity LaMA reconstruction saved to: {sora_output}")

    # 2. Real DALL-E 3 C2PA Provenance Scrubbing
    dalle_input = os.path.join(sample_dir, "sample_dalle_portrait.png")
    dalle_output = os.path.join(output_dir, "2_clean_dalle_c2pa_stripped.png")
    print("\n2. Scrubbing Authentic OpenAI DALL-E 3 C2PA Provenance Manifest...")
    before_meta = remover.inspect(dalle_input)
    print(f"   Original C2PA Manifests Detected: {before_meta.get('has_c2pa_manifest')}")
    print(f"   Original JUMBF Binary Markers: {before_meta.get('c2pa_binary_markers')}")

    remover.strip_metadata(
        input_path=dalle_input,
        output_path=dalle_output
    )
    after_meta = remover.inspect(dalle_output)
    print(f"   ✓ After Scrubbing C2PA Detected: {after_meta.get('has_c2pa_manifest')}")
    print(f"   ✓ After Scrubbing JUMBF Markers: {after_meta.get('c2pa_binary_markers')}")
    print(f"   ✓ Saved to: {dalle_output}")

    # 3. Real AI Text Steganography & Zero-Width Watermark Removal
    print("\n3. Sanitizing AI-Generated Text with Invisible Unicode Steganography...")
    raw_ai_text = (
        "Artificial Intelligence\u200B models\u200C embed\u200D invisible\uFEFF "
        "tracking tags\u2060 to trace \u202Dsession provenance\u202C."
    )
    print(f"   Raw Text (repr): {repr(raw_ai_text)}")
    inspection = remover.inspect_text(raw_ai_text)
    print(f"   Hidden Steganography Characters Found: {inspection['total_hidden_chars']}")
    print(f"   Detected Marks: {inspection['detected_marks']}")

    clean_text = remover.clean_text(raw_ai_text)
    print(f"   ✓ Cleaned Output: {clean_text}")

    # 4. Real Document Sanitization (Markdown & DOCX)
    print("\n4. Sanitizing Real AI Document Files (Markdown & DOCX)...")
    doc_dir = os.path.join(examples_dir, "sample_documents")
    
    # 4a. Clean Markdown Document
    md_in = os.path.join(doc_dir, "sample_ai_essay.md")
    md_out = os.path.join(output_dir, "3_clean_ai_essay.md")
    md_stats = remover.clean_document(md_in, md_out)
    print(f"   ✓ Cleaned Markdown ({md_in}) -> {md_out} (Stripped: {md_stats['total_hidden_chars']} hidden chars)")

    # 4b. Clean DOCX Word Document
    docx_in = os.path.join(doc_dir, "sample_ai_report.docx")
    docx_out = os.path.join(output_dir, "3_clean_ai_report.docx")
    docx_stats = remover.clean_document(docx_in, docx_out)
    print(f"   ✓ Sanitized DOCX ({docx_in}) -> {docx_out} (Stripped: {docx_stats['total_hidden_chars']} hidden chars)")

    # 5. Invisible Pixel Digital Watermark Neutralization (Google SynthID / FFT)
    print("\n5. Neutralizing Invisible Frequency-Domain Watermarks (SynthID / FFT)...")
    fft_output = os.path.join(output_dir, "4_synthid_perturbed.png")
    remover.perturb_invisible(
        input_path=sora_input,
        output_path=fft_output,
        method="fft",
        intensity=2.0
    )
    print(f"   ✓ Saved perturbed asset to: {fft_output}")

    print("\n==========================================================")
    print(" All real-world examples executed successfully!")
    print(f" Cleaned outputs available at: {output_dir}")
    print("==========================================================")


if __name__ == "__main__":
    main()
