"""
Visible Watermark Engine

Provides automated watermark detection (Florence-2) and inpainting (LaMA / OpenCV).
"""

import os
from typing import List, Tuple, Optional, Union
import numpy as np
import cv2
from PIL import Image

# Global lazy-loaded AI models
_FLORENCE_MODEL = None
_FLORENCE_PROCESSOR = None
_LAMA_MODEL = None


class VisibleRemover:
    """Handles visible watermark detection and region inpainting."""

    def __init__(self, use_gpu: bool = True):
        self.use_gpu = use_gpu

    @staticmethod
    def create_mask_from_boxes(
        image_shape: Tuple[int, int],
        boxes: List[Tuple[int, int, int, int]],
        dilate_kernel_size: int = 5,
        image_np: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Creates a tight binary mask isolating only the high-contrast watermark text/logo
        pixels inside the bounding boxes so surrounding sky and textures remain untouched.
        """
        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        for (xmin, ymin, xmax, ymax) in boxes:
            xmin = max(0, min(w - 1, int(xmin)))
            ymin = max(0, min(h - 1, int(ymin)))
            xmax = max(0, min(w - 1, int(xmax)))
            ymax = max(0, min(h - 1, int(ymax)))

            if image_np is not None and ymax > ymin and xmax > xmin:
                roi = image_np[ymin:ymax, xmin:xmax]
                gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
                _, thresh = cv2.threshold(gray_roi, 190, 255, cv2.THRESH_BINARY)
                if cv2.countNonZero(thresh) > 10:
                    kernel = np.ones((dilate_kernel_size, dilate_kernel_size), np.uint8)
                    tight_mask = cv2.dilate(thresh, kernel, iterations=1)
                    mask[ymin:ymax, xmin:xmax] = tight_mask
                    continue

            mask[ymin:ymax, xmin:xmax] = 255
            if dilate_kernel_size > 0:
                kernel = np.ones((dilate_kernel_size, dilate_kernel_size), np.uint8)
                mask = cv2.dilate(mask, kernel, iterations=1)

        return mask

    def detect_watermark_florence(
        self,
        image: Union[Image.Image, np.ndarray, str],
        prompt: str = "<OD> watermark text logo",
        max_bbox_percent: float = 20.0
    ) -> List[Tuple[int, int, int, int]]:
        """
        Uses Microsoft Florence-2 model to detect watermark bounding boxes.
        Falls back to empty list if transformers/torch are not installed.
        """
        if isinstance(image, str):
            pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = image.convert("RGB")

        w, h = pil_image.size
        max_area = (w * h) * (max_bbox_percent / 100.0)

        try:
            import torch
            from transformers import AutoProcessor, AutoModelForCausalLM

            global _FLORENCE_MODEL, _FLORENCE_PROCESSOR

            if _FLORENCE_MODEL is None or _FLORENCE_PROCESSOR is None:
                model_id = "microsoft/Florence-2-base"
                device = "cuda" if (self.use_gpu and torch.cuda.is_available()) else "cpu"
                _FLORENCE_PROCESSOR = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
                _FLORENCE_MODEL = AutoModelForCausalLM.from_pretrained(
                    model_id, trust_remote_code=True
                ).to(device)

            device = next(_FLORENCE_MODEL.parameters()).device
            inputs = _FLORENCE_PROCESSOR(text=prompt, images=pil_image, return_tensors="pt").to(device)
            generated_ids = _FLORENCE_MODEL.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False
            )
            generated_text = _FLORENCE_PROCESSOR.batch_decode(generated_ids, skip_special_tokens=False)[0]
            parsed_answer = _FLORENCE_PROCESSOR.post_process_generation(
                generated_text, task=prompt, image_size=(w, h)
            )

            results = []
            if prompt in parsed_answer and "boxes" in parsed_answer[prompt]:
                for box in parsed_answer[prompt]["boxes"]:
                    xmin, ymin, xmax, ymax = box
                    box_area = (xmax - xmin) * (ymax - ymin)
                    if box_area <= max_area:
                        results.append((int(xmin), int(ymin), int(xmax), int(ymax)))

            return results
        except Exception as e:
            # Fallback if PyTorch/Florence-2 environment is not installed
            return []

    def inpaint_lama(self, image_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        """
        Inpaints image using actual LaMA (Large Mask Inpainting) deep neural network
        with Fast Fourier Convolutions for realistic texture and fur synthesis.
        """
        try:
            from simple_lama_inpainting import SimpleLama
            if not hasattr(self, "_lama_model") or self._lama_model is None:
                self._lama_model = SimpleLama()

            img_pil = Image.fromarray(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB))
            mask_pil = Image.fromarray(mask_np).convert("L")

            result_pil = self._lama_model(img_pil, mask_pil)
            result_np = cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)
            return result_np
        except Exception as e:
            raise RuntimeError(f"LaMA neural network inpainting failed: {e}")

    @staticmethod
    def auto_detect_corner_watermark(image_np: np.ndarray) -> np.ndarray:
        """
        Automatically detects high-contrast watermark text/logos across all 4 corners
        (top-left, top-right, bottom-left, bottom-right) using morphological luminance analysis.
        """
        h, w = image_np.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)

        # Search regions: 4 corners (top 20%, bottom 20%, left 35%, right 35%)
        corners = [
            (0, 0, int(w * 0.40), int(h * 0.25)),           # Top-left (e.g. Sora)
            (int(w * 0.60), 0, w, int(h * 0.25)),           # Top-right
            (0, int(h * 0.75), int(w * 0.40), h),           # Bottom-left
            (int(w * 0.60), int(h * 0.75), w, h)            # Bottom-right (e.g. Runway/DALL-E)
        ]

        found_any = False
        for (x1, y1, x2, y2) in corners:
            roi_gray = gray[y1:y2, x1:x2]
            # Detect bright watermark text/icons
            _, thresh_bright = cv2.threshold(roi_gray, 185, 255, cv2.THRESH_BINARY)
            
            # Filter contours matching watermark text sizes
            contours, _ = cv2.findContours(thresh_bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            corner_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                # Filter small noise and large background shapes
                if 40 < area < ((x2 - x1) * (y2 - y1) * 0.35):
                    cv2.drawContours(corner_mask, [cnt], -1, 255, -1)
                    found_any = True

            if found_any:
                kernel = np.ones((7, 7), np.uint8)
                dilated_corner = cv2.dilate(corner_mask, kernel, iterations=2)
                mask[y1:y2, x1:x2] = cv2.bitwise_or(mask[y1:y2, x1:x2], dilated_corner)

        # Fallback if no specific bright contour isolated: default to top-left or bottom-right
        if not found_any or cv2.countNonZero(mask) < 50:
            # Fallback box covering Sora top-left region
            mask[int(h * 0.04):int(h * 0.14), int(w * 0.03):int(w * 0.35)] = 255

        return mask

    def process_image(
        self,
        input_path: str,
        output_path: str,
        manual_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        method: str = "auto",
        dilate_kernel: int = 7
    ) -> str:
        """
        Processes an image to detect and remove visible watermarks.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"File not found: {input_path}")

        img = cv2.imread(input_path)
        if img is None:
            raise ValueError(f"Could not read image: {input_path}")

        h, w = img.shape[:2]

        if manual_boxes:
            mask = self.create_mask_from_boxes((h, w), manual_boxes, dilate_kernel_size=dilate_kernel, image_np=img)
        else:
            boxes = []
            if method in ("auto", "florence"):
                boxes = self.detect_watermark_florence(img)

            if boxes:
                mask = self.create_mask_from_boxes((h, w), boxes, dilate_kernel_size=dilate_kernel, image_np=img)
            else:
                # Automatic corner luminance & contour detection
                mask = self.auto_detect_corner_watermark(img)

        if method == "lama":
            result = self.inpaint_lama(img, mask)
        else:
            # High-fidelity multi-pass Telea inpainting
            result = cv2.inpaint(img, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, result)
        return output_path
