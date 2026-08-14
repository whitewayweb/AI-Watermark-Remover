"""
Command Line Interface for AI-Watermark-Remover
"""

import os
import sys
import click
from ai_watermark_remover.api import WatermarkRemover


@click.group()
@click.version_option(package_name="ai-watermark-remover", message="AI-Watermark-Remover v%(version)s by White Way Web")
def main():
    """AI-Watermark-Remover CLI: Remove visible watermarks, strip C2PA metadata, and process AI media files."""
    pass


@main.command(name="remove-visible")
@click.argument("input_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
@click.option("--method", type=click.Choice(["auto", "lama", "opencv"]), default="auto", help="Inpainting method.")
@click.option("--kernel", default=7, help="Dilate mask kernel size.")
def remove_visible(input_path: str, output_path: str, method: str, kernel: int):
    """Remove visible logos, badges, and text watermarks from an image."""
    remover = WatermarkRemover()
    click.echo(f"Processing visible watermark: {input_path} -> {output_path} (method={method})...")
    out = remover.remove_visible(input_path, output_path, method=method, dilate_kernel=kernel)
    click.echo(f"✓ Saved to {out}")


@main.command(name="strip-metadata")
@click.argument("input_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
def strip_metadata(input_path: str, output_path: str):
    """Strip C2PA, EXIF, and provenance metadata from an image."""
    remover = WatermarkRemover()
    click.echo(f"Stripping metadata: {input_path} -> {output_path}...")
    out = remover.strip_metadata(input_path, output_path)
    click.echo(f"✓ Metadata stripped, saved to {out}")


@main.command(name="perturb-invisible")
@click.argument("input_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
@click.option("--method", type=click.Choice(["fft", "jitter"]), default="fft", help="Perturbation technique.")
@click.option("--intensity", default=2.0, help="Perturbation intensity.")
def perturb_invisible(input_path: str, output_path: str, method: str, intensity: float):
    """Neutralize invisible digital watermarks (SynthID / Steganography)."""
    remover = WatermarkRemover()
    click.echo(f"Applying invisible perturbation ({method}): {input_path} -> {output_path}...")
    out = remover.perturb_invisible(input_path, output_path, method=method, intensity=intensity)
    click.echo(f"✓ Saved to {out}")


@main.command(name="process-video")
@click.argument("input_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
@click.option("--skip", default=5, help="Frame detection skip count.")
def process_video(input_path: str, output_path: str, skip: int):
    """Process a video file to remove watermarks across frames while preserving audio."""
    remover = WatermarkRemover()
    click.echo(f"Processing video: {input_path} -> {output_path} (detection_skip={skip})...")
    out = remover.process_video(input_path, output_path, detection_skip=skip)
    click.echo(f"✓ Video processed, saved to {out}")


@main.command(name="inspect")
@click.argument("input_path", type=click.Path(exists=True))
def inspect_media(input_path: str):
    """Inspect media or text file for EXIF, C2PA, or Unicode watermarks."""
    remover = WatermarkRemover()
    result = remover.inspect(input_path)
    click.echo(f"Inspection for {input_path}:")
    for k, v in result.items():
        click.echo(f"  {k}: {v}")


@main.command(name="clean-text")
@click.argument("input_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
def clean_text_cmd(input_path: str, output_path: str):
    """Strip invisible Unicode watermarks and zero-width characters from text/markdown."""
    remover = WatermarkRemover()
    stats = remover.clean_document(input_path, output_path)
    click.echo(f"✓ Cleaned text saved to: {output_path}")
    click.echo(f"  Hidden characters stripped: {stats.get('total_hidden_chars', 0)}")


@main.command(name="clean-doc")
@click.argument("input_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
def clean_doc_cmd(input_path: str, output_path: str):
    """Sanitize documents (DOCX, ODT, MD, TXT, HTML) from metadata and Unicode watermarks."""
    remover = WatermarkRemover()
    stats = remover.clean_document(input_path, output_path)
    click.echo(f"✓ Sanitized document saved to: {output_path}")
    click.echo(f"  Hidden characters stripped: {stats.get('total_hidden_chars', 0)}")



@main.command(name="gui")
@click.option("--browser", is_flag=True, help="Launch interface in default web browser (HTTP server mode).")
@click.option("--port", default=8080, help="Port for web server mode.")
def launch_gui(browser: bool, port: int):
    """Launch desktop graphical interface or browser web server."""
    if browser:
        from ai_watermark_remover.gui.server import start_browser_ui
        click.echo(f"Launching AI-Watermark-Remover Web UI at http://127.0.0.1:{port}...")
        start_browser_ui(port=port)
    else:
        try:
            from ai_watermark_remover.gui.app import start_gui
            click.echo("Launching AI-Watermark-Remover Desktop GUI...")
            start_gui()
        except Exception:
            from ai_watermark_remover.gui.server import start_browser_ui
            click.echo(f"PyWebview not available, falling back to Web UI at http://127.0.0.1:{port}...")
            start_browser_ui(port=port)


@main.command(name="web")
@click.option("--port", default=8080, help="Port for web server.")
def launch_web(port: int):
    """Launch interactive browser Web UI."""
    from ai_watermark_remover.gui.server import start_browser_ui
    click.echo(f"Launching AI-Watermark-Remover Web UI at http://127.0.0.1:{port}...")
    start_browser_ui(port=port)


if __name__ == "__main__":
    main()
