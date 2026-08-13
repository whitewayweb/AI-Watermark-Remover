# AI-Watermark-Remover

> Modular, Open-Source AI Watermark Removal and Provenance Metadata Scrubbing Library. Developed & Maintained by **White Way Web**.

[![PyPI Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](https://pypi.org/project/ai-watermark-remover/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-brightgreen.svg)](https://python.org)

## Overview

**AI-Watermark-Remover** (`ai-watermark-remover`) is a Python library and CLI/GUI tool for detecting, removing, and neutralizing AI watermarks across **images and videos** (including Sora, Runway, Midjourney, DALL-E, and Stable Diffusion).

Unlike basic overlay removal tools, `ai-watermark-remover` provides **multi-layer protection**:
1. **Visible Watermark Removal**: Zero-shot AI watermark detection via **Florence-2** and high-fidelity inpainting via **LaMA** (with lightweight OpenCV fallbacks).
2. **Provenance Metadata Scrubbing**: Complete removal of attached **C2PA manifests**, EXIF tags, IPTC data, and tracking headers.
3. **Invisible Signal Perturbations**: Neutralizes pixel-level digital watermarks (such as **Google SynthID**) using Fast Fourier Transform (FFT) sub-band filtering and spatial noise jitter.
4. **Video Processing**: Processes video frame sequences while preserving original audio streams via **FFmpeg**.

---

## Installation

### Basic Installation (Lightweight / Core Engine)
```bash
pip install ai-watermark-remover
```

### Full AI Support (Florence-2 + LaMA Models)
```bash
pip install "ai-watermark-remover[ai]"
```

### With PyWebview GUI
```bash
pip install "ai-watermark-remover[all]"
```

---

## Runnable Examples

Users can test the library immediately using the built-in example generator and test script:

```bash
# Run the complete example pipeline (Generates sample assets & runs all engines)
python examples/run_examples.py
```

This will automatically create a sample watermarked test image with EXIF metadata in `examples/sample_images/` and output all cleaned files to `examples/output_results/`.

---

## Python API Usage

```python
from ai_watermark_remover import WatermarkRemover

# Initialize unified engine
remover = WatermarkRemover(use_gpu=True)

# 1. Remove visible logos / text / stamps
remover.remove_visible(
    input_path="ai_image.png",
    output_path="clean_image.png",
    method="auto"  # 'auto' uses Florence-2 + LaMA
)

# 2. Strip C2PA and EXIF provenance metadata
remover.strip_metadata(
    input_path="ai_image.png",
    output_path="scrubbed_image.png"
)

# 3. Neutralize invisible digital watermarks (SynthID / Steganography)
remover.perturb_invisible(
    input_path="ai_image.png",
    output_path="perturbed_image.png",
    method="fft"  # 'fft' or 'jitter'
)

# 4. Process video files (preserving audio)
remover.process_video(
    input_path="sora_video.mp4",
    output_path="clean_video.mp4",
    detection_skip=5
)

# 5. Inspect media metadata
info = remover.inspect("ai_image.png")
print(info)
```

---

## CLI Usage

```bash
# Remove visible watermark
ai-watermark-remover remove-visible input.png output.png --method auto

# Strip C2PA & EXIF metadata
ai-watermark-remover strip-metadata input.png output.png

# Neutralize invisible watermarks
ai-watermark-remover perturb-invisible input.png output.png --method fft

# Process video file
ai-watermark-remover process-video input.mp4 output.mp4 --skip 5

# Inspect media metadata
ai-watermark-remover inspect input.png

# Launch Interactive Web UI in any Browser (http://127.0.0.1:5000)
ai-watermark-remover web

# Launch Desktop App GUI
ai-watermark-remover gui
```

---

## Architecture & Core Modules

```
ai_watermark_remover/
├── core/
│   ├── visible.py      # Florence-2 detection + LaMA inpainting
│   ├── metadata.py     # C2PA, EXIF, IPTC & XMP header scrubber
│   ├── invisible.py    # FFT frequency & spatial noise perturber
│   └── video.py        # FFmpeg video frame & audio pipeline
├── gui/
│   └── app.py          # PyWebview GUI application & JS bridge
├── api.py              # Unified WatermarkRemover API class
└── cli.py              # Click terminal interface
```

---

## License & Attribution

Licensed under the [MIT License](LICENSE).  
Developed and maintained by **[White Way Web](https://github.com/whitewayweb)**.
