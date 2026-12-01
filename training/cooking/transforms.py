"""Image transforms: gray-world, resize, ImageNet normalization, lighting/color jitter."""
from __future__ import annotations

import cv2
import numpy as np

cv2.setNumThreads(0)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def illum_normalize(frame_bgr: np.ndarray) -> np.ndarray:
    """Gray-world: normalize the channel means to ~110 (mid-gray) to remove the
    color cast / brightness of the kitchen, for robustness to different lighting."""
    f = frame_bgr.astype(np.float32)
    # per-channel mean (B, G, R); floored at 1.0 to avoid division by 0 on black frames
    means = np.maximum(f.reshape(-1, 3).mean(axis=0), 1.0)
    # 110 = mid-gray reference; clamped so that dark frames are not over-amplified
    scale = np.clip(110.0 / means, 0.5, 2.0)
    return np.clip(f * scale, 0, 255).astype(np.uint8)

def jitter_lighting(frame_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Lighting/color augmentation: gamma + brightness + HSV jitter. Used only
    in the feature cache, to teach invariance to new kitchens and lighting."""
    img = frame_bgr.astype(np.float32)
    # gamma in [0.6, 1.5]: < 1 brightens, > 1 darkens (non-linearly)
    img = np.clip(((img / 255.0) ** float(rng.uniform(0.6, 1.5))) * 255.0, 0, 255)
    # linear brightness gain + offset
    img = np.clip(img * float(rng.uniform(0.75, 1.3)) + float(rng.uniform(-30, 30)), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    # hue shift in [-20, 20] out of 180: simulates changes in the light's tint
    hsv[..., 0] = (hsv[..., 0] + int(rng.integers(-20, 21))) % 180
    # saturation scale in [0.7, 1.3]: more or less saturated
    hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(0.7, 1.3)), 0, 255)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

def to_model_input(crop_bgr: np.ndarray, size: int) -> np.ndarray:
    """Full pipeline: gray-world -> resize -> RGB -> ImageNet normalization (HWC float32)."""
    img = illum_normalize(crop_bgr)
    rgb = cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD
