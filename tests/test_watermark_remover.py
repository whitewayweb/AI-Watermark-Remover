"""
Unit and Integration Tests for AI-Watermark-Remover
"""

import os
import unittest
import tempfile
import numpy as np
import cv2
from PIL import Image

from ai_watermark_remover import WatermarkRemover, MetadataScrubber, VisibleRemover, InvisiblePerturber


class TestAIWatermarkRemover(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = self.tmp_dir.name
        
        # Create a sample test image with EXIF metadata and a visible text stamp
        self.sample_img_path = os.path.join(self.tmp_path, "sample_watermark.jpg")
        img_np = np.ones((200, 200, 3), dtype=np.uint8) * 200
        cv2.rectangle(img_np, (120, 150), (190, 190), (0, 0, 255), -1)
        cv2.putText(img_np, "AI-WM", (125, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        pil_img = Image.fromarray(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB))
        exif = pil_img.getexif()
        exif[0x010e] = "Synthetic Test Image with AI Watermark"
        exif[0x0131] = "White Way Web AI Engine"
        pil_img.save(self.sample_img_path, "JPEG", exif=exif)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_metadata_scrubber(self):
        out_path = os.path.join(self.tmp_path, "scrubbed.jpg")
        inspect_before = MetadataScrubber.inspect_metadata(self.sample_img_path)
        self.assertTrue(inspect_before["has_exif"])

        MetadataScrubber.strip_metadata(self.sample_img_path, out_path)
        self.assertTrue(os.path.exists(out_path))

        inspect_after = MetadataScrubber.inspect_metadata(out_path)
        self.assertFalse(inspect_after["has_exif"])

    def test_visible_remover_mask_creation(self):
        shape = (200, 200)
        boxes = [(100, 100, 150, 150)]
        mask = VisibleRemover.create_mask_from_boxes(shape, boxes, dilate_kernel_size=5)
        self.assertEqual(mask.shape, (200, 200))
        self.assertEqual(mask[120, 120], 255)
        self.assertEqual(mask[10, 10], 0)

    def test_visible_remover_inpainting(self):
        out_path = os.path.join(self.tmp_path, "inpainted.jpg")
        remover = VisibleRemover(use_gpu=False)
        manual_boxes = [(120, 150, 190, 190)]
        remover.process_image(
            input_path=self.sample_img_path,
            output_path=out_path,
            manual_boxes=manual_boxes,
            method="opencv"
        )
        self.assertTrue(os.path.exists(out_path))
        self.assertGreater(os.path.getsize(out_path), 0)

    def test_invisible_perturber(self):
        out_path = os.path.join(self.tmp_path, "perturbed.jpg")
        perturber = InvisiblePerturber()
        perturber.perturb_image(
            input_path=self.sample_img_path,
            output_path=out_path,
            method="fft",
            intensity=2.0
        )
        self.assertTrue(os.path.exists(out_path))
        self.assertGreater(os.path.getsize(out_path), 0)

    def test_unified_watermark_remover_api(self):
        remover = WatermarkRemover(use_gpu=False)
        out_vis = os.path.join(self.tmp_path, "api_visible.jpg")
        out_meta = os.path.join(self.tmp_path, "api_meta.jpg")
        out_inv = os.path.join(self.tmp_path, "api_inv.jpg")

        remover.remove_visible(self.sample_img_path, out_vis, method="opencv")
        remover.strip_metadata(self.sample_img_path, out_meta)
        remover.perturb_invisible(self.sample_img_path, out_inv)

        self.assertTrue(os.path.exists(out_vis))
        self.assertTrue(os.path.exists(out_meta))
        self.assertTrue(os.path.exists(out_inv))


if __name__ == "__main__":
    unittest.main()
