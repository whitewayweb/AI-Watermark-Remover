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
        dilate_kernel_size: int = 5
    ) -> np.ndarray:
        """
        Creates a binary mask (2D uint8 numpy array) from bounding boxes.

        Args:
            image_shape: (height, width) tuple.
            boxes: List of (xmin, ymin, xmax, ymax) coordinate tuples.
            dilate_kernel_size: Size of kernel for morphological mask expansion.

        Returns:
            Binary mask (255 for watermark region, 0 elsewhere).
        """
        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        for (xmin, ymin, xmax, ymax) in boxes:
            xmin = max(0, min(w - 1, int(xmin)))
            ymin = max(0, min(h - 1, int(ymin)))
            xmax = max(0, min(w - 1, int(xmax)))
            ymax = max(0, min(h - 1, int(ymax)))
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

    def inpaint_lama(
        self,
        image_np: np.ndarray,
        mask_np: np.ndarray
    ) -> np.ndarray:
        """
        Inpaints image using LaMA (Large Mask Inpainting) model if available,
        otherwise falls back to OpenCV Telea algorithm.
        """
        try:
            from simple_lama_inpainting import SimpleLama
            global _LAMA_MODEL

            if _LAMA_MODEL is None:
                _LAMA_MODEL = SimpleLama()

            pil_img = Image.fromarray(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB))
            pil_mask = Image.fromarray(mask_np).convert("L")
            result_pil = _LAMA_MODEL(pil_img, pil_mask)

            return cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)
        except Exception:
            # Fallback to OpenCV Telea inpainting
            return cv2.inpaint(image_np, mask_np, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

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

        Args:
            input_path: Input image file path.
            output_path: Output image file path.
            manual_boxes: Optional list of explicit (xmin, ymin, xmax, ymax) boxes.
            method: 'auto' (Florence-2 + LaMA), 'lama', or 'opencv'.
            dilate_kernel: Kernel size for expanding mask boundary.

        Returns:
            Output file path.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"File not found: {input_path}")

        img = cv2.imread(input_path)
        if img is None:
            raise ValueError(f"Could not read image: {input_path}")

        h, w = img.shape[:2]

        boxes = manual_boxes if manual_boxes else []
        if not boxes and method in ("auto", "florence"):
            boxes = self.detect_watermark_florence(img)

        # Default fallback box if no watermark detected automatically (bottom-right corner heuristic)
        if not boxes and manual_boxes is None:
            # Bottom-right corner region box heuristic for standard corner badges
            boxes = [(int(w * 0.75), int(h * 0.88), int(w * 0.98), int(h * 0.98))]

        mask = self.create_mask_from_boxes((h, w), boxes, dilate_kernel_size=dilate_kernel)

        if method == "opencv":
            result = cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        else:
            result = self.inpaint_lama(img, mask)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, result)
        return output_path
