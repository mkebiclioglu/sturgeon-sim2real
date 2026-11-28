"""Controls derived on the laptop from the simulator's underwater video.

blur: approximation of Cosmos' "medium" blur preset (cosmos-framework commit a3fb346,
augmentors/transfer_control_input/control_input.py + blur.py): downscale x2 (area), bilateral filter
(sigma_color 150, sigma_space 100) + Gaussian (sigma 12.5), upscale, then a x10 down-up resample (cubic).
It carries the colour and haze distribution of the physically rendered water into Cosmos.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np


def blur_frame(f: np.ndarray) -> np.ndarray:
    H, W = f.shape[:2]
    s = cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    s = cv2.bilateralFilter(s, 9, 150, 100)
    s = cv2.GaussianBlur(s, (0, 0), 12.5 / 2)
    s = cv2.resize(s, (W, H), interpolation=cv2.INTER_LINEAR)
    small = cv2.resize(s, (W // 10, H // 10), interpolation=cv2.INTER_CUBIC)
    return np.clip(cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)


def make_blur_control(vision_mp4: Path, out_mp4: Path, fps: int) -> Path:
    frames = [blur_frame(f) for f in iio.imiter(vision_mp4)]
    iio.imwrite(out_mp4, np.stack(frames), fps=fps, codec="libx264", output_params=["-crf", "14"], macro_block_size=1)
    return out_mp4
