# IR Colorization — Bhartiya Antariksh Hackathon 2026
## Problem Statement 10: TIR Super-Resolution + Colorization

---

## 1. Problem Statement

**Input**: Thermal Infrared (TIR) satellite imagery at **200m resolution** (single channel — grayscale heat map)

**Output**: 
- Super-resolved TIR at **100m resolution** (2× upscaling)
- Synthetic **RGB colorized** version of the 100m TIR image

**Goal**: Transform a single-channel thermal image into a meaningful 3-channel color representation that highlights terrain features, vegetation, water bodies, and urban areas.

---

## 2. Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Language** | Python 3.10 | Core programming |
| **Deep Learning** | PyTorch 2.12.1+cu126 | Model training & inference |
| **GPU** | NVIDIA RTX 3050 (6GB) | CUDA-accelerated training |
| **Satellite Data** | Google Earth Engine (GEE) | Landsat 9 data download |
| **Image Processing** | OpenCV 4.13.0 | Image resizing, augmentation |
| **GeoTIFF I/O** | Rasterio 1.4.4 | Reading/writing satellite imagery |
| **Numerical** | NumPy 2.2.6 | Array operations |
| **Visualization** | Matplotlib | Comparison plots |
| **Progress** | tqdm | Training progress bars |

---

## 3. Dataset

### Data Source
- **Satellite**: Landsat 9 (OLI/TIRS sensors)
- **Bands Used**:
  - B2 (Blue), B3 (Green), B4 (Red) — for RGB ground truth
  - B10 (Thermal Infrared) — input for colorization
- **Collection**: `LANDSAT/LC09/C02/T1_L2` (Level 2, surface reflectance)

### Data Collection Pipeline
```
Google Earth Engine API
        ↓
Download 24 scenes across 12 Indian regions
        ↓
Clip to 15km radius (stay under 50MB GEE limit)
        ↓
Export as GeoTIFF (uint16, 30m native resolution)
        ↓
driver.py → Downscale to 200m (TIR) and 100m (RGB)
        ↓
create_patches.py → Extract 256×256 patches
        ↓
147 total patches (52 with real color, 95 degenerate)
```

### Geographic Coverage (24 scenes)
| Region | Scenes | Terrain Type |
|--------|--------|--------------|
| Rajasthan | 2 | Desert, arid |
| Kerala | 2 | Tropical forest |
| Mumbai | 2 | Urban coastal |
| Uttar Pradesh | 2 | Agricultural plains |
| Kashmir | 2 | Himalayan mountains |
| West Bengal | 2 | Mangrove (Sundarbans) |
| Maharashtra | 2 | Deccan plateau |
| Gujarat | 1 | Coastal |
| Odisha | 1 | Coastal |
| Punjab | 2 | Agricultural plains |
| Andhra Pradesh | 1 | River delta |
| Assam | 1 | Wetland |

---

## 4. Pipeline Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    INFERENCE PIPELINE                     │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Input: 200m TIR GeoTIFF (single band, uint16)          │
│         ↓                                                │
│  ┌──────────────────┐                                   │
│  │  SUPER-RESOLUTION │  Lanczos 2× upscale              │
│  │  (Classical)      │  200m → 100m                     │
│  └──────────────────┘                                   │
│         ↓                                                │
│  100m TIR (512×512, single band)                        │
│         ↓                                                │
│  ┌──────────────────┐                                   │
│  │  COLORIZATION     │  SmallUNet neural network        │
│  │  (Deep Learning)  │  1ch TIR → 3ch BGR               │
│  └──────────────────┘                                   │
│         ↓                                                │
│  Output: 100m Colorized RGB (512×512, 3 bands)         │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

---

## 5. Model Architecture — SmallUNet

### Design
```
Input (1×256×256)
    │
    ├── Encoder Block 1 (64 channels) ──→ Skip Connection 1
    │       ↓ MaxPool
    ├── Encoder Block 2 (128 channels) ──→ Skip Connection 2
    │       ↓ MaxPool
    ├── Encoder Block 3 (256 channels) ──→ Skip Connection 3
    │       ↓ MaxPool
    │
    ├── Bottleneck (512 channels)
    │
    ├── Decoder Block 3 (256 channels) ←── Skip Connection 3
    │       ↓ UpConv
    ├── Decoder Block 2 (128 channels) ←── Skip Connection 2
    │       ↓ UpConv
    ├── Decoder Block 1 (64 channels) ←── Skip Connection 1
    │       ↓ UpConv
    │
    └── Output (3×256×256, Sigmoid)
```

### Specifications
| Parameter | Value |
|-----------|-------|
| Architecture | 3-level U-Net with skip connections |
| Input channels | 1 (TIR grayscale) |
| Output channels | 3 (BGR color) |
| Base channels | 64 |
| Total parameters | ~1.86M |
| Activation | ReLU (hidden), Sigmoid (output) |
| ConvBlock | Conv2d(3×3) → ReLU → Conv2d(3×3) → ReLU |

---

## 6. Training Details

### Configuration
| Parameter | Value |
|-----------|-------|
| Loss function | L1Loss |
| Optimizer | AdamW |
| Learning rate | 1×10⁻³ |
| LR scheduler | Cosine annealing |
| Batch size | 4 |
| Max epochs | 500 |
| Early stopping patience | 150 |
| Mixed precision | AMP autocast (GPU) |
| Input size | 256×256 |
| Normalization | Percentile-based (2nd–98th) |

### Data Augmentation
| Augmentation | Probability | Description |
|-------------|-------------|-------------|
| Horizontal flip | 50% | Mirror left-right |
| Vertical flip | 50% | Mirror top-bottom |
| 90° rotation | 75% | Random 90/180/270° |
| Brightness jitter | 100% | ±15% brightness |
| Contrast jitter | 100% | ±20% contrast |
| Gaussian noise | 50% | Sensor noise on TIR |
| Channel dropout | 10% | Zero one RGB channel |
| Rectangular erasing | 30% | Mask 10-20% of RGB |
| Affine translate | 100% | ±5% shift |

### Training Results
| Metric | Before Filtering | After Filtering |
|--------|-----------------|-----------------|
| Training patches | 147 (95 degenerate) | 40 (all color) |
| Best loss | 0.20 | 0.167 |
| Epochs to converge | Never converged | ~350 |
| Output quality | Monochrome gray | Diverse colors |

---

## 7. Key Discovery — Degenerate Patches

### The Problem
**95 out of 147 patches (65%) were degenerate** — their RGB channels were nearly identical (correlation >0.98), making them effectively grayscale.

### Why It Happened
1. **GEE resized clips** (19 patches): 15km clips were too small at 200m resolution, so they were upscaled — losing all color variation
2. **Low-contrast Landsat scenes**: Some scenes had uniform terrain (all desert, all forest) with minimal RGB variation
3. **Percentile normalization**: Compressing the dynamic range amplified noise in low-contrast patches

### The Fix
```python
def _is_degenerate_rgb(rgb, corr_threshold=0.98, std_threshold=0.03):
    """Skip patches where R≈G≈B (grayscale) or very low contrast."""
    r, g = rgb[0].flatten(), rgb[1].flatten()
    corr_rg = np.corrcoef(r, g)[0, 1]
    std_r = rgb[0].std()
    return corr_rg > corr_threshold or std_r < std_threshold
```

### Impact
- **Before**: Model learned to output gray (mean of all training data)
- **After**: Model learned real color mappings (green vegetation, blue water, brown terrain)

---

## 8. Inference Pipeline Details

### Super-Resolution (Classical)
- **Method**: Lanczos interpolation (2× upscale)
- **Why classical**: No training needed, fast, produces clean upscaled TIR
- **Alternative considered**: SRCNN/ESPCN (neural SR) — deferred due to time

### Colorization (Neural)
- **Tiling**: Input divided into 256×256 tiles with overlap
- **Overlap**: 64 pixels (25% of tile size)
- **Blending**: Gaussian-weighted averaging (sigma=64) — eliminates checkerboard artifacts
- **Post-processing**: Per-channel percentile stretch for visualization

### Output Format
```
output/model_outputs/
├── tir_superresolved_100m/
│   └── <product_id>.tif      # 1-band, 512×512, uint16
├── colorized_tir_100m/
│   └── <product_id>.tif      # 3-band BGR, 512×512, uint16
└── sample_results/
    └── <product_id>_comparison.png  # Side-by-side visualization
```

---

## 9. Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| GEE exports producing 0 KB files | Used `getDownloadUrl(format='GEO_TIFF')` instead of `geemap.ee_export_image` — geemap produces uint8 thumbnails |
| WRS coordinate approximation off by 6° | Used `image.geometry().centroid()` for accurate region center |
| Small GEE clips (<256px at 200m) | Resized to 256×256/512×512 using cv2.resize |
| Checkerboard artifacts in output | Gaussian-weighted tiling with 64px overlap |
| Model outputs monochrome gray | Filtered 95 degenerate grayscale patches from training |
| 5 scenes had no data in date range | Used 2024-01-01 to 2024-12-31; some WRS path/rows empty |
| PyTorch CUDA timeout | Downloaded .whl manually, installed offline |

---

## 10. Results

### Visual Comparison
```
Raw TIR 200m          SR TIR 100m          Colorized TIR 100m
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│              │     │              │     │  🟢 🟣 ⬜    │
│  Grayscale   │ →   │  Grayscale   │ →   │  Green areas │
│  Heat map    │     │  2× sharper  │     │  Purple terrain│
│              │     │              │     │  White water  │
└──────────────┘     └──────────────┘     └──────────────┘
```

### Quantitative Metrics
| Metric | Value |
|--------|-------|
| Training time | ~15 minutes (500 epochs, RTX 3050) |
| Inference time | ~2 seconds per scene |
| Best training loss | 0.167 (L1) |
| Model size | 7.1 MB (weights only) |
| Parameters | 1.86M |

---

## 11. File Structure

```
IR-colorization-BAH2026/
├── CLAUDE.md                    # AI assistant context
├── PPT.md                       # This file
├── driver.py                    # Full pipeline orchestrator
├── inference.py                 # Inference pipeline
├── train_colorizer.py           # Training script
├── make_demo_input.py           # Demo data generator
├── ml_pipeline/
│   ├── __init__.py
│   ├── models.py                # SmallUNet, VGGPerceptualLoss
│   ├── data.py                  # Dataset, augmentation, filtering
│   ├── sr.py                    # Super-resolution (Lanczos)
│   ├── losses.py                # Custom loss functions
│   └── metrics.py               # PSNR, SSIM metrics
├── scripts/
│   ├── download.py              # GEE data downloader
│   ├── download_config.json     # 24 scenes config
│   └── create_patches.py        # Patch extraction
├── models/
│   └── colorizer_unet.pth       # Trained model weights
├── input/
│   └── demo_product/
│       └── demo_product_B10.TIF # Demo TIR input
├── output/
│   ├── patches/                 # 147 training patches
│   │   ├── LC08_L2SP_*/        # 8 Landsat scenes × 16 patches
│   │   └── LC09_*/             # 19 GEE clips × 1 patch
│   └── model_outputs/           # Inference outputs
│       ├── tir_superresolved_100m/
│       ├── colorized_tir_100m/
│       └── sample_results/
└── .venv/                       # Python virtual environment
```

---

## 12. How to Run

### Setup
```bash
# Activate environment
.\.venv\Scripts\activate

# Verify CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### Training
```bash
python train_colorizer.py --epochs 500 --batch-size 4 --lr 0.001 --patience 150
```

### Inference
```bash
python inference.py input\demo_product\demo_product_B10.TIF --model models\colorizer_unet.pth
```

### Full Pipeline (with real data)
```bash
# Download data from GEE
python scripts/download.py

# Create patches
python scripts/create_patches.py

# Train model
python train_colorizer.py

# Run inference
python inference.py <path_to_tir.tif> --model models\colorizer_unet.pth
```

---

## 13. Future Improvements

### Quick Wins
- [ ] Add more diverse training data (different seasons, sensors)
- [ ] Increase model capacity (base_channels: 64 → 128)
- [ ] Add perceptual loss (VGG feature matching)
- [ ] Test different SR methods (ESPCN, EDSR)

### Advanced
- [ ] Conditional GAN for more realistic colorization
- [ ] Multi-spectral input (use B2/B3/B4 alongside TIR)
- [ ] Attention gates in U-Net for better feature selection
- [ ] Test-time augmentation for more robust predictions

### Production
- [ ] Batch processing for multiple scenes
- [ ] Cloud masking for satellite imagery
- [ ] Quality metrics (PSNR, SSIM, LPIPS)
- [ ] Web demo interface

---

## 14. Team & Acknowledgments

- **Bhartiya Antariksh Hackathon 2026** — Problem Statement 10
- **ISRO** — Data source and problem definition
- **Google Earth Engine** — Satellite data access
- **PyTorch** — Deep learning framework
- **Landsat 9** — Satellite imagery (USGS/NASA)

---

*Generated for presentation preparation — PPT.md*
