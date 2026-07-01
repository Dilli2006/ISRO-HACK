from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.transform import Affine

from ml_pipeline.data import normalize_percentile
from ml_pipeline.models import build_colorizer
from ml_pipeline.sr import classical_super_resolve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TIR super-resolution and colorization inference.")
    parser.add_argument("tir_200m_tif", help="Input single-band 200m TIR GeoTIFF.")
    parser.add_argument("--model", default="models/colorizer_unet.pth")
    parser.add_argument("--output-root", default="output/model_outputs")
    parser.add_argument("--product-id", default=None)
    parser.add_argument("--sr-method", choices=["lanczos", "bicubic"], default="lanczos")
    parser.add_argument("--comparison-out", default=None)
    return parser.parse_args()


def stretch_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32, copy=False)
    lo, hi = np.percentile(arr, [2, 98])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255).astype(np.uint8)


def update_transform_for_scale(transform: Affine, scale: int) -> Affine:
    return transform * Affine.scale(1 / scale, 1 / scale)


def colorize_with_model(tir_100m: np.ndarray, model_path: Path) -> np.ndarray:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("WARNING: PyTorch unavailable; using deterministic pseudo-color fallback.")
        return pseudo_color_bgr(tir_100m)

    if not model_path.exists():
        print(f"WARNING: model not found at {model_path}; using deterministic pseudo-color fallback.")
        return pseudo_color_bgr(tir_100m)

    checkpoint = torch.load(model_path, map_location="cpu")
    base_channels = int(checkpoint.get("base_channels", 24))
    model = build_colorizer(base_channels)
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    img = tir_100m.astype(np.float32)
    if img.ndim == 3:
        img = img[0]
    x = normalize_percentile(img)
    h, w = x.shape
    tile_size = 256
    overlap = 64

    if h <= tile_size and w <= tile_size:
        tile = np.pad(x, ((0, tile_size - h), (0, tile_size - w)), mode='reflect')[:tile_size, :tile_size]
        tensor = torch.from_numpy(tile[None, None, ...]).to(device)
        with torch.no_grad():
            pred = model(tensor).cpu().numpy()[0, :, :h, :w]
    else:
        sigma = tile_size * 0.25
        ax = np.arange(tile_size) - tile_size / 2.0 + 0.5
        xx, yy = np.meshgrid(ax, ax)
        gaussian_weight = np.exp(-(xx**2 + yy**2) / (2 * sigma**2)).astype(np.float32)

        out = np.zeros((3, h, w), dtype=np.float32)
        weight = np.zeros((h, w), dtype=np.float32)

        for y in range(0, h, tile_size - overlap):
            for xi in range(0, w, tile_size - overlap):
                y_end = min(y + tile_size, h)
                x_end = min(xi + tile_size, w)
                y_start = max(0, y_end - tile_size)
                x_start = max(0, x_end - tile_size)

                tile = x[y_start:y_end, x_start:x_end]
                th, tw = tile.shape
                padded = np.pad(tile, ((0, tile_size - th), (0, tile_size - tw)), mode='reflect')[:tile_size, :tile_size]
                tensor = torch.from_numpy(padded[None, None, ...]).to(device)
                with torch.no_grad():
                    pred_tile = model(tensor).cpu().numpy()[0, :, :th, :tw]

                w_local = gaussian_weight[:th, :tw]
                out[:, y_start:y_end, x_start:x_end] += pred_tile * w_local
                weight[y_start:y_end, x_start:x_end] += w_local

        weight = np.maximum(weight, 1e-6)
        out /= weight[np.newaxis, ...]
        pred = out

    rgb_uint16 = np.clip(pred * 65535.0, 0, 65535).astype(np.uint16)
    return rgb_uint16[[2, 1, 0], ...]


def pseudo_color_bgr(tir_100m: np.ndarray) -> np.ndarray:
    import cv2

    gray = stretch_uint8(tir_100m[0] if tir_100m.ndim == 3 else tir_100m)
    bgr8 = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    bgr16 = (bgr8.astype(np.uint16) * 257)
    return np.moveaxis(bgr16, -1, 0)


def stretch_uint8_perchannel(arr: np.ndarray) -> np.ndarray:
    """Per-channel percentile stretch to uint8. Handles both 2D and 3D arrays."""
    arr = arr.astype(np.float32, copy=False)
    if arr.ndim == 2:
        return stretch_uint8(arr)
    # 3D: stretch each channel independently
    out = np.empty_like(arr, dtype=np.uint8)
    for c in range(arr.shape[-1]):
        ch = arr[..., c]
        lo, hi = np.percentile(ch, [2, 98])
        if hi <= lo:
            hi = lo + 1.0
        out[..., c] = np.clip((ch - lo) / (hi - lo), 0.0, 1.0) * 255
    return out


def save_comparison(raw: np.ndarray, sr: np.ndarray, bgr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.moveaxis(bgr[[2, 1, 0], ...], 0, -1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(stretch_uint8(raw), cmap="gray")
    axes[0].set_title("Raw TIR 200m")
    axes[1].imshow(stretch_uint8(sr), cmap="gray")
    axes[1].set_title("SR TIR 100m")
    axes[2].imshow(stretch_uint8_perchannel(rgb))
    axes[2].set_title("Colorized TIR 100m")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    input_path = Path(args.tir_200m_tif)
    product_id = args.product_id or input_path.stem
    output_root = Path(args.output_root)
    sr_dir = output_root / "tir_superresolved_100m"
    color_dir = output_root / "colorized_tir_100m"
    sr_dir.mkdir(parents=True, exist_ok=True)
    color_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(input_path) as src:
        raw = src.read(1)
        profile = src.profile.copy()
        transform = src.transform

    sr = classical_super_resolve(raw, scale=2, method=args.sr_method)
    sr_2d = sr[0]

    sr_profile = profile.copy()
    sr_profile.update(
        height=sr_2d.shape[0],
        width=sr_2d.shape[1],
        count=1,
        dtype=str(sr_2d.dtype),
        transform=update_transform_for_scale(transform, 2),
    )
    sr_path = sr_dir / f"{product_id}.tif"
    with rasterio.open(sr_path, "w", **sr_profile) as dst:
        dst.write(sr_2d, 1)

    bgr = colorize_with_model(sr, Path(args.model))
    color_profile = sr_profile.copy()
    color_profile.update(count=3, dtype=str(bgr.dtype))
    color_path = color_dir / f"{product_id}.tif"
    with rasterio.open(color_path, "w", **color_profile) as dst:
        dst.write(bgr)

    comparison_path = Path(args.comparison_out) if args.comparison_out else output_root / "sample_results" / f"{product_id}_comparison.png"
    save_comparison(raw, sr_2d, bgr, comparison_path)

    print(f"sr_output={sr_path}")
    print(f"color_output={color_path}")
    print("color_band_order=B,G,R")
    print(f"comparison={comparison_path}")


if __name__ == "__main__":
    main()
