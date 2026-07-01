from __future__ import annotations

import argparse
from pathlib import Path

from ml_pipeline.data import find_patch_dirs, summarize_arrays


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect .npy patch shapes and radiometric ranges.")
    parser.add_argument("--patch-root", default="output/patches")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    samples = find_patch_dirs(args.patch_root)[: args.limit]
    if not samples:
        raise SystemExit(f"No complete patch samples found under {args.patch_root}")

    for sample in samples:
        print(f"[{sample}]")
        paths = [
            sample / "tir_200m.npy",
            sample / "tir_100m_512.npy",
            sample / "rgb_100m_512.npy",
        ]
        for summary in summarize_arrays(paths):
            print(
                f"  {summary.path.name}: shape={summary.shape} dtype={summary.dtype} "
                f"min={summary.min:.3f} max={summary.max:.3f} mean={summary.mean:.3f} "
                f"nan={summary.has_nan} inf={summary.has_inf}"
            )


if __name__ == "__main__":
    main()

