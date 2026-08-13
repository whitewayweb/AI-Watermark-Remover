"""
Invisible Watermark Perturbation Engine

Applies spatial, high-frequency, and Fast Fourier Transform (FFT) perturbations
to disrupt pixel-level digital watermarks (e.g. SynthID, RivaGAN, DCT/DWT steganography).
"""

import os
from typing import Tuple
import numpy as np
import cv2


class InvisiblePerturber:
    """Applies perceptual noise and frequency transforms to break invisible digital watermarks."""

    @staticmethod
    def apply_frequency_perturbation(
        image_np: np.ndarray,
        radius_ratio: float = 0.95
    ) -> np.ndarray:
        """
        Applies a high-frequency sub-band mask in the 2D Fourier domain (FFT)
        to suppress invisible watermark frequency spikes.

        Args:
            image_np: BGR image array.
            radius_ratio: Normalized radius cutoff (0.8 - 0.98).

        Returns:
            Perturbed BGR image.
        """
        result_channels = []

        for c in range(3):
            channel = image_np[:, :, c].astype(np.float32)
            dft = np.fft.fft2(channel)
            dft_shift = np.fft.fftshift(dft)

            rows, cols = channel.shape
            crow, ccol = rows // 2, cols // 2
            mask = np.ones((rows, cols), np.float32)

            r = int(min(crow, ccol) * radius_ratio)
            y, x = np.ogrid[:rows, :cols]
            mask_area = (x - ccol) ** 2 + (y - crow) ** 2 > r ** 2
            
            # Subtle attenuation of extreme high frequencies
            dft_shift[mask_area] *= 0.85

            f_ishift = np.fft.ifftshift(dft_shift)
            img_back = np.fft.ifft2(f_ishift)
            img_back = np.abs(img_back)

            result_channels.append(np.clip(img_back, 0, 255).astype(np.uint8))

        return cv2.merge(result_channels)

    @staticmethod
    def apply_spatial_jitter(
        image_np: np.ndarray,
        intensity: float = 2.0
    ) -> np.ndarray:
        """
        Adds high-frequency Gaussian noise jitter to disrupt latent watermark signals.

        Args:
            image_np: BGR image array.
            intensity: Standard deviation of noise.

        Returns:
            Perturbed BGR image.
        """
        noise = np.random.normal(0, intensity, image_np.shape).astype(np.float32)
        noisy_img = image_np.astype(np.float32) + noise
        return np.clip(noisy_img, 0, 255).astype(np.uint8)

    def perturb_image(
        self,
        input_path: str,
        output_path: str,
        method: str = "fft",
        intensity: float = 2.0
    ) -> str:
        """
        Processes an image to neutralize invisible digital watermarks.

        Args:
            input_path: Input image path.
            output_path: Output image path.
            method: 'fft' (Fourier Transform) or 'jitter' (Spatial Noise Jitter).
            intensity: Jitter intensity or FFT radius ratio multiplier.

        Returns:
            Output image path.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        img = cv2.imread(input_path)
        if img is None:
            raise ValueError(f"Could not read image: {input_path}")

        if method == "jitter":
            result = self.apply_spatial_jitter(img, intensity=intensity)
        else:
            radius = max(0.7, min(0.98, 1.0 - (intensity * 0.02)))
            result = self.apply_frequency_perturbation(img, radius_ratio=radius)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, result)
        return output_path
