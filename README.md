# ISRO-HACK 2026

## TIR Super-Resolution + Colorization Pipeline

Bhartiya Antariksh Hackathon 2026 — Problem Statement 10

### Overview

This repository implements a complete pipeline for transforming Thermal Infrared (TIR) satellite imagery into interpretable, colorized visual representations.

**Two-Stage Pipeline:**
1. **Super-Resolution**: Upscale 200m TIR imagery to 100m resolution
2. **Colorization**: Synthesize RGB colors from the super-resolved TIR data

### Project Structure

```
ISRO-HACK/
├── driver.py                 # Main pipeline entry point
├── inference.py              # Inference pipeline
├── train_colorizer.py        # Training script
├── requirements.txt          # Python dependencies
├── ml_pipeline/              # Core ML modules
├── scripts/                  # Data processing scripts
├── utils/                    # Utility functions
├── tools/                    # Development tools
├── models/                   # Trained model weights
└── docs/                     # Documentation
```

### Quick Start

```bash
# Clone repository
git clone https://github.com/Dilli2006/ISRO-HACK.git
cd ISRO-HACK

# Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Run inference
python inference.py input\demo_product\demo_product_B10.TIF --model models\colorizer_unet.pth
```

### Model Architecture

- **SmallUNet**: 3-level encoder-decoder with skip connections
- **Input**: 1-channel TIR (256x256)
- **Output**: 3-channel BGR (256x256)
- **Parameters**: ~1.86M

### Training Results

- **Dataset**: 40 filtered color patches (from 147 total)
- **Key Finding**: 95/147 patches were degenerate (grayscale), filtering improved output
- **Best Loss**: 0.167 (L1Loss)
- **Epochs**: 500 with early stopping

### Data Download

Download Landsat 9 data via Google Earth Engine:

```bash
python scripts/download.py <product_id> <bands> <start_date> <end_date> <output_path> --ee_project_id <project_id>
```

Or use the bulk download script with `scripts/download_config.json`.

### Output Structure

```
output/model_outputs/
├── tir_superresolved_100m/
│   └── <product_id>.tif
├── colorized_tir_100m/
│   └── <product_id>.tif
└── sample_results/
    └── <product_id>_comparison.png
```

### Submission Requirements

1. **Codebase**: This GitHub repository
2. **Model Weights**: `models/colorizer_unet.pth`
3. **Technical Report**: `docs/TECHNICAL_REPORT.md`
4. **Sample Results**: Raw TIR → Super-Resolved TIR → Colorized TIR

### Team

- Dilli2006

### License

ISRO Bhartiya Antariksh Hackathon 2026
