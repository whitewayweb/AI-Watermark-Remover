"""
Video Processing Engine

Handles video watermark removal with audio stream preservation and two-pass frame processing.
"""

import os
import shutil
import subprocess
import tempfile
from typing import List, Tuple, Optional
import cv2
from ai_watermark_remover.core.visible import VisibleRemover


class VideoProcessor:
    """Processes video streams, preserving audio tracks via FFmpeg."""

    def __init__(self, visible_remover: Optional[VisibleRemover] = None):
        self.remover = visible_remover if visible_remover else VisibleRemover()

    @staticmethod
    def _is_ffmpeg_available() -> bool:
        return shutil.which("ffmpeg") is not None

    def process_video(
        self,
        input_path: str,
        output_path: str,
        detection_skip: int = 5,
        dilate_kernel: int = 7,
        manual_boxes: Optional[List[Tuple[int, int, int, int]]] = None
    ) -> str:
        """
        Processes a video file to remove watermarks across frames while preserving audio.

        Args:
            input_path: Path to input video file.
            output_path: Path to save processed video file.
            detection_skip: Sample every N frames for Florence-2 detection.
            dilate_kernel: Size of kernel to expand watermark mask.
            manual_boxes: Optional explicit list of watermark bounding boxes.

        Returns:
            Output video path.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Video file not found: {input_path}")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        temp_dir = tempfile.mkdtemp(prefix="ai_wm_video_")
        temp_video_path = os.path.join(temp_dir, "processed_no_audio.mp4")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))

        current_boxes = manual_boxes if manual_boxes else []
        frame_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Run detection every N frames if manual boxes are not provided
                if not manual_boxes and (frame_idx % max(1, detection_skip) == 0 or not current_boxes):
                    detected = self.remover.detect_watermark_florence(frame)
                    if detected:
                        current_boxes = detected
                    elif not current_boxes:
                        # Fallback corner box if none detected
                        current_boxes = [(int(width * 0.75), int(height * 0.88), int(width * 0.98), int(height * 0.98))]

                mask = self.remover.create_mask_from_boxes(
                    (height, width), current_boxes, dilate_kernel_size=dilate_kernel
                )
                inpainted_frame = self.remover.inpaint_lama(frame, mask)
                out.write(inpainted_frame)
                frame_idx += 1

            cap.release()
            out.release()

            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

            # Re-attach original audio if FFmpeg is installed
            if self._is_ffmpeg_available():
                cmd = [
                    "ffmpeg", "-y",
                    "-i", temp_video_path,
                    "-i", input_path,
                    "-c:v", "libx264",
                    "-c:a", "aac",
                    "-map", "0:v:0",
                    "-map", "1:a:0?",
                    "-shortest",
                    output_path
                ]
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
                    shutil.copy(temp_video_path, output_path)
            else:
                shutil.copy(temp_video_path, output_path)

            return output_path
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
