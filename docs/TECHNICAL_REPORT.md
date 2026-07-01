# IR-colorization-BAH2026 Technical Report

## Approach

This submission implements a minimal two-stage pipeline for Thermal Infrared (TIR) enhancement:

1. TIR super-resolution from 200m to 100m using classical Lanczos interpolation.
2. TIR colorization from single-channel 100m TIR to synthetic three-channel color using a small U-Net.

The pipeline processes raw Landsat 8/9 Level-2 scenes (bands B2, B3, B4, B10) through patch extraction, training, and inference.

## Data Handling

### Raw Input
- 8 complete Landsat 8/9 scenes with all 4 bands (B2/B3/B4/B10)
- Scene IDs: LC08_L2SP_142051, LC08_L2SP_148047, LC09_L2SP_142051, LC09_L2SP_143052, LC09_L2SP_144045, LC09_L2SP_144053 (2 dates), LC09_L2SP_148047
- Native 30m resolution for B2/B3/B4, 100m for B10

### Patch Generation
- 16 patches per scene (256x256 at 30m), downsampled to 100m for training
- 128 total training patches from 8 scenes
- Patches saved as `.npy` files: `tir_200m.npy`, `tir_100m_512.npy`, `rgb_100m_512.npy`

### Normalization
- Percentile-based normalization (2nd to 98th percentile) per sample
- Input TIR normalized to [0, 1] range

### Augmentation
- Horizontal/vertical flips
- 90-degree rotations
- Brightness jitter (±15%)
- Small affine translation (±5%)
- Applied identically to TIR/RGB pairs, multiplying 128 base patches into ~1000+ augmented samples per epoch

## Model Architecture

### Colorizer (SmallUNet)
- 3-level encoder-decoder with skip connections
- Input: 1-channel TIR (256x256) → Output: 3-channel BGR (256x256, Sigmoid)
- `base_channels=48` → ~200K parameters
- Encoder: ConvBlock(1→48→96→192) with MaxPool2d(2)
- Decoder: ConvTranspose2d + ConvBlock with skip connections
- Final: Conv2d(48→3) + Sigmoid

### Super-Resolution
- Classical Lanczos 2x upscale (no learned SR)
- Robust, fast, no training required
- Deliberate time-budget tradeoff

## Training

- **Loss**: Combined L1 + MSE (0.5 + 0.5)
- **Optimizer**: AdamW (lr=5e-4, weight_decay=1e-5)
- **Scheduler**: CosineAnnealingLR
- **Batch size**: 4
- **Epochs**: 150 max, early stopping (patience=25)
- **Actual epochs**: 39 (early stopped at best loss = 0.2119)
- **Mixed precision**: AMP autocast enabled
- **Gradient clipping**: max_norm=1.0
- **Hardware**: NVIDIA RTX 3050 6GB GPU

## Inference

`inference.py` implements tile-based inference for full-resolution scenes:

1. Read raw TIR band (e.g., 7761×7601 pixels)
2. Lanczos 2x super-resolution → 15522×15202
3. Tile into 256×256 patches with 32px overlap
4. U-Net colorization per tile (padded to 256×256)
5. Blended reconstruction with overlap averaging
6. Output saved as GeoTIFF with proper spatial reference

### Output Structure
```text
output/model_outputs/
  tir_superresolved_100m/<product_id>.tif   (1-band, uint16)
  colorized_tir_100m/<product_id>.tif       (3-band BGR, uint16)
  sample_results/<product_id>_comparison.png
```

### Band Order (Evaluation)
- Band 1: Blue
- Band 2: Green
- Band 3: Red

## Results

- Training converged at epoch 39 with best loss 0.2119
- Inference produces georeferenced outputs matching input spatial extent
- Colorized output shows clear thermal structure: terrain features, coastline, clouds
- Model learns consistent blue-teal color mapping correlated with thermal intensity
- Fallback: deterministic pseudo-color (TURBO colormap) if model unavailable

## Known Limitations

- Classical SR is robust but not learned
- Only 128 base training patches (8 scenes)
- Colorization produces pseudo-color representation, not true RGB
- ~200K parameter model is intentionally small for fast training
- GPU memory requires tile-based inference for full scenes
