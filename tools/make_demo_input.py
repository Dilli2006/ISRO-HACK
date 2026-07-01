from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a demo 200m TIR GeoTIFF from an included .npy patch.")
    parser.add_argument("--patch", default="output/patches/demo/sample_006/tir_200m.npy")
    parser.add_argument("--out", default="input/demo_product/demo_product_B10.TIF")
    args = parser.parse_args()

    patch = np.load(args.patch)
    if patch.ndim == 3:
        patch = patch[0]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": patch.shape[0],
        "width": patch.shape[1],
        "count": 1,
        "dtype": str(patch.dtype),
        "crs": "EPSG:4326",
        "transform": from_origin(0.0, 0.0, 200.0, 200.0),
    }
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(patch, 1)
    print(f"created={out}")


if __name__ == "__main__":
    main()

