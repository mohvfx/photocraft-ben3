"""I/O helpers for the BEN3 ONNX contract (shared by verify + example)."""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def preprocess(img: Image.Image, size: int) -> np.ndarray:
    """PIL image -> [1,3,size,size] float32 in [0,1], same resize as BEN3._pil_to_tensor."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LANCZOS4)
    return rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0


def alpha_to_uint8(mask: torch.Tensor, hw: tuple[int, int]) -> np.ndarray:
    """[B,1,H,W] float alpha -> [B,H,W] uint8 at target size (BEN3 postprocess math)."""
    m = F.interpolate(mask.float(), size=hw, mode="bilinear", align_corners=False)
    return m[:, 0].clamp_(0, 1).mul_(255).round_().byte().numpy()
