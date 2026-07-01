from __future__ import annotations

import cv2
import numpy as np


def classical_super_resolve(tir_200m: np.ndarray, scale: int = 2, method: str = "lanczos") -> np.ndarray:
    if tir_200m.ndim == 2:
        tir_200m = tir_200m[None, ...]
    interpolation = cv2.INTER_LANCZOS4 if method.lower() == "lanczos" else cv2.INTER_CUBIC
    channels = []
    for channel in tir_200m:
        h, w = channel.shape
        channels.append(cv2.resize(channel, (w * scale, h * scale), interpolation=interpolation))
    return np.stack(channels, axis=0).astype(tir_200m.dtype, copy=False)

