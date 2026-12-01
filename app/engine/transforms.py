from __future__ import annotations

import cv2
import numpy as np

try:
    import albumentations as A
except Exception:
    A = None

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def illum_normalize(frame_bgr: np.ndarray) -> np.ndarray:
    """Gray-world: bring the mean of each channel to a common neutral level.
    Removes the kitchen's color cast and brightness -> robust to different lighting.
    Applied to the crop BEFORE the backbone, both in the feature cache and live."""
    f = frame_bgr.astype(np.float32)
    means = np.maximum(f.reshape(-1, 3).mean(axis=0), 1.0)
    scale = np.clip(110.0 / means, 0.5, 2.0)
    return np.clip(f * scale, 0, 255).astype(np.uint8)


def jitter_lighting(frame_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Lighting/color augmentation (gamma, brightness, hue, saturation) to teach
    invariance to new kitchens and lighting. Used only when building the
    training feature cache."""
    img = frame_bgr.astype(np.float32)
    img = np.clip(((img / 255.0) ** float(rng.uniform(0.6, 1.5))) * 255.0, 0, 255)
    img = np.clip(img * float(rng.uniform(0.75, 1.3)) + float(rng.uniform(-30, 30)), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + int(rng.integers(-20, 21))) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(0.7, 1.3)), 0, 255)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


class ClipTransform:
    """Augmentation of a clip (list of BGR frames from the same moment).

    Geometry AND photometry are sampled ONCE and applied identically to every
    frame of the clip (via ReplayCompose). A clip is a short moment of cooking:
    lighting and framing must not "jitter" from frame to frame, otherwise
    temporal noise is introduced that confuses the TCN.
    """

    def __init__(self, cfg: dict, input_size: int, train: bool, normalize: bool = True):
        self.input_size = int(input_size)
        self.train = bool(train)
        self.normalize = bool(normalize)
        self.geo = None
        self.photo = None
        aug = cfg.get("augmentation", {}) if train else {}
        enable = bool(aug.get("enable_train_augmentation", False)) and train and A is not None
        if A is not None:
            geo_ops = []
            if enable and aug.get("random_resized_crop", False):
                geo_ops.append(A.RandomResizedCrop(size=(input_size, input_size), scale=(0.82, 1.0), ratio=(0.95, 1.05), p=0.7))
            else:
                geo_ops.append(A.Resize(input_size, input_size))
            if enable and aug.get("perspective", False):
                geo_ops.append(A.Perspective(scale=(0.02, 0.06), border_mode=cv2.BORDER_REFLECT_101, p=0.3))
            if enable and aug.get("small_rotation", False):
                geo_ops.append(A.Rotate(limit=10, border_mode=cv2.BORDER_REFLECT_101, p=0.5))
            if enable and aug.get("horizontal_flip", False):
                geo_ops.append(A.HorizontalFlip(p=0.5))
            self.geo = A.ReplayCompose(geo_ops)
            photo = []
            if enable and aug.get("brightness_contrast", False):
                photo.append(A.RandomBrightnessContrast(0.15, 0.15, p=0.6))
            if enable and aug.get("gamma", False):
                photo.append(A.RandomGamma(gamma_limit=(85, 115), p=0.4))
            if enable and aug.get("hue_saturation", False):
                photo.append(A.HueSaturationValue(5, 10, 8, p=0.4))
            if enable and aug.get("blur", False):
                photo.append(A.OneOf([A.GaussianBlur(blur_limit=(3, 5), p=1.0), A.MotionBlur(blur_limit=(3, 5), p=1.0)], p=0.2))
            if enable and aug.get("noise", False):
                try:
                    photo.append(A.GaussNoise(std_range=(0.02, 0.06), p=0.2))
                except TypeError:
                    photo.append(A.GaussNoise(var_limit=(5.0, 15.0), p=0.2))
            # ReplayCompose for photometry too: same lighting across the whole clip
            self.photo = A.ReplayCompose(photo) if photo else None

    @staticmethod
    def _apply_replay(compose, frames: list[np.ndarray]) -> list[np.ndarray]:
        first = compose(image=frames[0])
        replay = first["replay"]
        out = [first["image"]]
        out.extend(A.ReplayCompose.replay(replay, image=f)["image"] for f in frames[1:])
        return out

    def __call__(self, frames_bgr: list[np.ndarray]) -> list[np.ndarray]:
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
        out = self._apply_replay(self.geo, rgb) if self.geo is not None else [cv2.resize(f, (self.input_size, self.input_size)) for f in rgb]
        if self.photo is not None:
            out = self._apply_replay(self.photo, out)
        resized = []
        for frame in out:
            if frame.shape[:2] != (self.input_size, self.input_size):
                frame = cv2.resize(frame, (self.input_size, self.input_size))
            resized.append(frame)
        if not self.normalize:
            return [np.ascontiguousarray(frame) for frame in resized]

        norm = []
        for frame in resized:
            x = frame.astype(np.float32) / 255.0
            norm.append((x - IMAGENET_MEAN) / IMAGENET_STD)
        return norm
