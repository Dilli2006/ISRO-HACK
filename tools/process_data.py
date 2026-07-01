"""Process raw Landsat band TIFs into training patches."""
from __future__ import annotations

import os
import glob
import numpy as np
import tifffile
import cv2
from pathlib import Path


INPUT_DIR = "input"
OUTPUT_DIR = "output"
PATCH_SIZE = 256


def find_bands(scene_dir: Path):
    """Find B2, B3, B4, B10 TIFs in a scene folder."""
    b2 = b3 = b4 = b10 = None
    for f in scene_dir.iterdir():
        name = f.name.upper()
        if name.endswith(('.TIF', '.TIFF')):
            if '_B2' in name or '_SR_B2' in name:
                b2 = f
            elif '_B3' in name or '_SR_B3' in name:
                b3 = f
            elif '_B4' in name or '_SR_B4' in name:
                b4 = f
            elif '_B10' in name or '_ST_B10' in name:
                b10 = f
    if all([b2, b3, b4, b10]):
        return b2, b3, b4, b10
    return None


def merge_rgb(b2_path, b3_path, b4_path):
    """Merge B2(blue), B3(green), B4(red) into RGB array (3, H, W)."""
    b2 = tifffile.imread(str(b2_path))
    b3 = tifffile.imread(str(b3_path))
    b4 = tifffile.imread(str(b4_path))
    return np.stack([b4, b3, b2], axis=0)  # RGB order


def downscale(arr: np.ndarray, factor: float) -> np.ndarray:
    """Downscale each channel using area interpolation."""
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    result = []
    for ch in arr:
        h, w = ch.shape
        new_h = int(round(h / factor))
        new_w = int(round(w / factor))
        result.append(cv2.resize(ch, (new_w, new_h), interpolation=cv2.INTER_AREA))
    return np.stack(result, axis=0)


def extract_patches(tir_200m, tir_100m, rgb_100m, patch_size, step=None):
    """Extract co-registered patch triplets."""
    if step is None:
        step = patch_size

    _, h200, w200 = tir_200m.shape
    patches = []
    for y in range(0, h200 - patch_size + 1, step):
        for x in range(0, w200 - patch_size + 1, step):
            tir200_patch = tir_200m[:, y:y+patch_size, x:x+patch_size]

            y100, x100 = 2*y, 2*x
            ps = patch_size * 2
            tir100_patch = tir_100m[:, y100:y100+ps, x100:x100+ps]
            rgb100_patch = rgb_100m[:, y100:y100+ps, x100:x100+ps]

            if tir100_patch.shape[-2:] != (ps, ps) or rgb100_patch.shape[-2:] != (ps, ps):
                continue

            patches.append((tir200_patch, tir100_patch, rgb100_patch))
    return patches


def save_png(data, path):
    """Save CHW array as visualization PNG."""
    if data.ndim == 3:
        arr = np.moveaxis(data, 0, -1)
    else:
        arr = data
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, [2, 98])
    if hi <= lo:
        hi = lo + 1
    arr = np.clip((arr - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), arr)


def process_scene(scene_dir: Path, output_root: Path, patch_size=256):
    """Process one Landsat scene into training patches."""
    scene_id = scene_dir.name
    print(f"\nProcessing: {scene_id}")

    bands = find_bands(scene_dir)
    if bands is None:
        print(f"  SKIPPED: missing one or more bands")
        return 0

    b2_path, b3_path, b4_path, b10_path = bands
    print(f"  B2: {b2_path.name}")
    print(f"  B3: {b3_path.name}")
    print(f"  B4: {b4_path.name}")
    print(f"  B10: {b10_path.name}")

    # 1. Merge RGB (B4=Red, B3=Green, B2=Blue) at 30m
    print("  Merging RGB bands...")
    rgb_30m = merge_rgb(b2_path, b3_path, b4_path)
    print(f"  RGB 30m shape: {rgb_30m.shape}")

    # 2. Downscale RGB to 100m (3.33x)
    print("  Downscaling RGB to 100m...")
    rgb_100m = downscale(rgb_30m, 3.33)
    print(f"  RGB 100m shape: {rgb_100m.shape}")

    # 3. Read TIR (B10 at 100m native) and downscale to 200m
    print("  Reading TIR band...")
    tir_100m = tifffile.imread(str(b10_path))
    if tir_100m.ndim == 2:
        tir_100m = tir_100m[np.newaxis, ...]
    print(f"  TIR native shape: {tir_100m.shape}")

    tir_200m = downscale(tir_100m, 2.0)
    print(f"  TIR 200m shape: {tir_200m.shape}")

    # 4. Trim to common size
    min_h = min(tir_200m.shape[1], tir_100m.shape[1]//2, rgb_100m.shape[1]//2)
    min_w = min(tir_200m.shape[2], tir_100m.shape[2]//2, rgb_100m.shape[2]//2)

    # Ensure divisible by patch_size
    min_h = (min_h // patch_size) * patch_size
    min_w = (min_w // patch_size) * patch_size

    tir_200m = tir_200m[:, :min_h, :min_w]
    tir_100m = tir_100m[:, :min_h*2, :min_w*2]
    rgb_100m = rgb_100m[:, :min_h*2, :min_w*2]

    # 5. Extract patches
    print(f"  Extracting {patch_size}x{patch_size} patches...")
    patches = extract_patches(tir_200m, tir_100m, rgb_100m, patch_size)
    print(f"  Found {len(patches)} patches")

    # 6. Save patches
    scene_output = output_root / scene_id
    for i, (tir200, tir100, rgb100) in enumerate(patches):
        sample_dir = scene_output / f"sample_{i:03d}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        np.save(sample_dir / "tir_200m.npy", tir200)
        np.save(sample_dir / "tir_100m_512.npy", tir100)
        np.save(sample_dir / "rgb_100m_512.npy", rgb100)

        save_png(tir200, sample_dir / "tir_200m.png")
        save_png(tir100, sample_dir / "tir_100m_512.png")
        save_png(rgb100, sample_dir / "rgb_100m_512.png")

    print(f"  Saved {len(patches)} patches to {scene_output}")
    return len(patches)


def main():
    input_root = Path(INPUT_DIR)
    output_root = Path(OUTPUT_DIR) / "patches"

    # Skip demo_product and any folders starting with _
    scene_dirs = sorted([
        d for d in input_root.iterdir()
        if d.is_dir() and not d.name.startswith('_') and d.name != 'demo_product'
    ])

    print(f"Found {len(scene_dirs)} scenes to process")
    total_patches = 0

    for scene_dir in scene_dirs:
        count = process_scene(scene_dir, output_root)
        total_patches += count

    print(f"\n=== DONE: {total_patches} total patches from {len(scene_dirs)} scenes ===")
    print(f"Patches saved to: {output_root}")


if __name__ == "__main__":
    main()
