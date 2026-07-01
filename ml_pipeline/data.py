from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


def load_npy(path: str | Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim == 3 and arr.shape[-1] in (1, 3) and arr.shape[0] not in (1, 3):
        arr = np.moveaxis(arr, -1, 0)
    return arr


def normalize_percentile(arr: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    out = np.empty_like(arr, dtype=np.float32)
    for channel in range(arr.shape[0]):
        band = arr[channel]
        lo = float(np.percentile(band, low))
        hi = float(np.percentile(band, high))
        if hi <= lo:
            hi = lo + 1.0
        out[channel] = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
    return out


def resize_chw(arr: np.ndarray, size: tuple[int, int], interpolation: int) -> np.ndarray:
    channels = []
    for channel in arr:
        channels.append(cv2.resize(channel, size, interpolation=interpolation))
    return np.stack(channels, axis=0)


def augment_pair(tir: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply identical random augmentations to both TIR and RGB (C,H,W) pairs."""
    rng = np.random.default_rng()

    # Random horizontal flip (50%)
    if rng.random() < 0.5:
        tir = np.flip(tir, axis=-1).copy()
        rgb = np.flip(rgb, axis=-1).copy()

    # Random vertical flip (50%)
    if rng.random() < 0.5:
        tir = np.flip(tir, axis=-2).copy()
        rgb = np.flip(rgb, axis=-2).copy()

    # Random 90-degree rotation (25% each for 90, 180, 270)
    k = rng.choice([0, 1, 2, 3], p=[0.25, 0.25, 0.25, 0.25])
    if k > 0:
        tir = np.rot90(tir, k, axes=(-2, -1)).copy()
        rgb = np.rot90(rgb, k, axes=(-2, -1)).copy()

    # Random brightness jitter (±15%) — applied identically
    brightness = rng.uniform(0.85, 1.15)
    tir = np.clip(tir * brightness, 0.0, 1.0).astype(np.float32)
    rgb = np.clip(rgb * brightness, 0.0, 1.0).astype(np.float32)

    # Random contrast jitter (±20%) — applied identically to both
    contrast = rng.uniform(0.8, 1.2)
    for arr in [tir, rgb]:
        mean = arr.mean(axis=(-2, -1), keepdims=True)
        arr[:] = np.clip((arr - mean) * contrast + mean, 0.0, 1.0)

    # Random Gaussian noise on TIR only (sensor noise simulation)
    if rng.random() < 0.5:
        noise_std = rng.uniform(0.01, 0.03)
        noise = rng.normal(0, noise_std, tir.shape).astype(np.float32)
        tir = np.clip(tir + noise, 0.0, 1.0).astype(np.float32)

    # Random channel dropout on RGB (10% probability — zero one channel)
    if rng.random() < 0.1:
        c = int(rng.integers(0, 3))
        rgb[c] = 0.0

    # Random rectangular erasing on RGB (10-20% of area)
    if rng.random() < 0.3:
        h, w = rgb.shape[-2], rgb.shape[-1]
        erase_h = int(rng.uniform(0.1, 0.2) * h)
        erase_w = int(rng.uniform(0.1, 0.2) * w)
        y0 = int(rng.integers(0, max(h - erase_h, 1)))
        x0 = int(rng.integers(0, max(w - erase_w, 1)))
        rgb[:, y0:y0 + erase_h, x0:x0 + erase_w] = 0.0

    # Random small affine: translate up to 5% in each axis
    max_shift = 0.05
    dx = int(rng.uniform(-max_shift, max_shift) * tir.shape[-1])
    dy = int(rng.uniform(-max_shift, max_shift) * tir.shape[-2])
    if dx != 0 or dy != 0:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        tir_new = np.empty_like(tir)
        rgb_new = np.empty_like(rgb)
        for c in range(tir.shape[0]):
            tir_new[c] = cv2.warpAffine(tir[c], M, (tir.shape[-1], tir.shape[-2]), borderMode=cv2.BORDER_REFLECT)
        for c in range(rgb.shape[0]):
            rgb_new[c] = cv2.warpAffine(rgb[c], M, (rgb.shape[-1], rgb.shape[-2]), borderMode=cv2.BORDER_REFLECT)
        tir = tir_new
        rgb = rgb_new

    return tir, rgb


def _is_degenerate_rgb(rgb: np.ndarray, corr_threshold: float = 0.98, std_threshold: float = 0.03) -> bool:
    """Check if an RGB patch is degenerate (grayscale or uniform).

    Args:
        rgb: (3, H, W) normalized float32 array [0, 1].
        corr_threshold: Skip if R-G correlation exceeds this.
        std_threshold: Skip if R channel std is below this.
    """
    r = rgb[0].flatten()
    g = rgb[1].flatten()
    corr_rg = float(np.corrcoef(r, g)[0, 1])
    std_r = float(rgb[0].std())
    return corr_rg > corr_threshold or std_r < std_threshold


def find_patch_dirs(patch_root: str | Path, filter_zeros: bool = True, filter_degenerate: bool = False) -> list[Path]:
    root = Path(patch_root)
    dirs = sorted(
        p
        for p in root.glob("*/*")
        if p.is_dir()
        and (p / "tir_200m.npy").exists()
        and (p / "tir_100m_512.npy").exists()
        and (p / "rgb_100m_512.npy").exists()
    )
    if filter_zeros or filter_degenerate:
        valid = []
        for d in dirs:
            tir = np.load(d / "tir_100m_512.npy")
            if filter_zeros and tir.max() <= 0:
                continue
            if filter_degenerate:
                rgb = load_npy(d / "rgb_100m_512.npy")
                rgb_n = normalize_percentile(rgb)
                if _is_degenerate_rgb(rgb_n):
                    continue
            valid.append(d)
        return valid
    return dirs


@dataclass(frozen=True)
class PatchSummary:
    path: Path
    shape: tuple[int, ...]
    dtype: str
    min: float
    max: float
    mean: float
    has_nan: bool
    has_inf: bool


def summarize_arrays(paths: Iterable[str | Path]) -> list[PatchSummary]:
    summaries = []
    for path in paths:
        p = Path(path)
        arr = np.load(p)
        summaries.append(
            PatchSummary(
                path=p,
                shape=arr.shape,
                dtype=str(arr.dtype),
                min=float(np.nanmin(arr)),
                max=float(np.nanmax(arr)),
                mean=float(np.nanmean(arr)),
                has_nan=bool(np.isnan(arr).any()),
                has_inf=bool(np.isinf(arr).any()),
            )
        )
    return summaries


class SRPatchDataset:
    def __init__(self, patch_root: str | Path):
        try:
            import torch
            from torch.utils.data import Dataset
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for SRPatchDataset.") from exc

        class _Dataset(Dataset):
            def __init__(self, patch_dirs: list[Path]):
                self.patch_dirs = patch_dirs

            def __len__(self) -> int:
                return len(self.patch_dirs)

            def __getitem__(self, index: int):
                sample = self.patch_dirs[index]
                low = normalize_percentile(load_npy(sample / "tir_200m.npy"))
                high = normalize_percentile(load_npy(sample / "tir_100m_512.npy"))
                return torch.from_numpy(low), torch.from_numpy(high)

        self.dataset = _Dataset(find_patch_dirs(patch_root))


class ColorizationPatchDataset:
    def __init__(self, patch_root: str | Path, patch_size: int = 256, augment: bool = False):
        try:
            import torch
            from torch.utils.data import Dataset
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for ColorizationPatchDataset.") from exc

        class _Dataset(Dataset):
            def __init__(self, patch_dirs: list[Path], size: int, do_augment: bool):
                self.patch_dirs = patch_dirs
                self.size = size
                self.do_augment = do_augment

            def __len__(self) -> int:
                return len(self.patch_dirs)

            def __getitem__(self, index: int):
                sample = self.patch_dirs[index]
                tir = load_npy(sample / "tir_100m_512.npy")
                rgb = load_npy(sample / "rgb_100m_512.npy")
                tir = resize_chw(tir, (self.size, self.size), cv2.INTER_AREA)
                rgb = resize_chw(rgb, (self.size, self.size), cv2.INTER_AREA)
                tir = normalize_percentile(tir)
                rgb = normalize_percentile(rgb)
                if self.do_augment:
                    tir, rgb = augment_pair(tir, rgb)
                return torch.from_numpy(tir), torch.from_numpy(rgb)

        self.dataset = _Dataset(find_patch_dirs(patch_root, filter_degenerate=True), patch_size, augment)

