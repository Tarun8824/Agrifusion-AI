# AgriFusionAI: Optical-SAR Deep Learning Fusion for All-Weather Precision Agriculture LULC

AgriFusionAI is a deep learning system designed for academic capstone research and precision agricultural land-cover monitoring. It fuses **Sentinel-2 multi-spectral optical imagery** with **Sentinel-1 Synthetic Aperture Radar (SAR)** to overcome cloud-cover and atmospheric limitations.

---

## Academic Context & Problem Statement
- **Optical Imagery (Sentinel-2)**: Offers rich spectral indices (NDVI, NDRE, EVI) vital for differentiating crop varieties and vegetative stages. However, cloud cover and haze obscure up to 60–70% of optical observations in tropical and temperate growing regions.
- **SAR Imagery (Sentinel-1)**: Operates in the C-band microwave spectrum (~5.4 GHz). It penetrates clouds, fog, and precipitation while sensitive to surface roughness, soil moisture, and canopy dielectric geometry (via dual-polarization $VV$ and $VH$). However, SAR suffers from multiplicative speckle noise and lacks multi-spectral resolution.
- **The Core Solution**: AgriFusionAI co-registers, filters, and tiles paired optical-SAR datasets, passing them into a dual-branch neural architecture with cross-attention and a spatial-temporal Transformer bottleneck for pixel-accurate Land Use and Land Cover (LULC) semantic segmentation.

---

## Directory Structure
```
AgriFusionAI/
├── configs/                   # Experiment and pipeline YAML configurations
│   ├── data_config.yaml       # Region bounds, date range, bands, patch size
│   ├── model_config.yaml      # Baseline and fusion model hyperparameters
│   └── train_config.yaml      # Loss weights, optimizer, and scheduler settings
├── data/
│   ├── raw/                   # Raw multi-spectral & SAR GeoTIFFs
│   ├── processed/             # Preprocessed paired 128x128 patches
│   │   ├── patches/           # Train/Val/Test spatial partitions
│   │   └── manifest.csv       # Patch spatial coordinates and metadata
│   └── samples/               # Lightweight synthetic benchmark tiles
├── src/
│   ├── data_pipeline/         # GEE ingestion, speckle filter, coregistration, tiling
│   ├── models/                # Optical-only, SAR-only, and Fusion architectures
│   ├── training/              # Training loops, loss functions (Focal + Dice)
│   └── evaluation/            # Confusion matrices, per-class F1, and mIoU
├── app/                       # Streamlit interactive decision-support application
├── notebooks/                 # Academic exploration and visual demonstrations
├── tests/                     # Shape, alignment, and spatial integrity tests
├── pyproject.toml             # Project metadata and package setup
└── requirements.txt           # Pinned dependencies
```

---

## Methodology & Pipeline Overview
1. **Google Earth Engine Data Fetching**: Cloud-screened Sentinel-2 L2A median composites, Sentinel-1 GRD IW $VV/VH$ scenes, and ESA WorldCover 10m labels.
2. **Speckle Suppression**: Refined Lee speckle filter with local statistics.
3. **Sub-Pixel Co-registration**: Unified 10m spatial grid reprojection using `rasterio`.
4. **Tiling & Spatial Disjoint Splitting**: 128x128 pixel patch extraction with geographic block-based train/validation/test partitions to prevent spatial autocorrelation leakage.
5. **Deep Learning Fusion**: Dual-encoder feature extraction with cross-modal attention and shared semantic segmentation decoder head.

---

## Interactive Decision-Support Frontend & Execution

### 1. Launch the Interactive Web Application
Run the Streamlit application with the launcher:
```bash
python run_app.py
```
Or directly via Streamlit:
```bash
streamlit run app/main.py
```

#### Frontend Features:
- **🛰️ Multi-Modal Satellite Sensor Inspector**: Side-by-side True Color (RGB), False Color Infrared (CIR), Sentinel-1 SAR Dual-Pol composite, and ESA WorldCover ground truth.
- **☁️ Real-Time Cloud Obscuration Simulator**: Interactive 0% to 100% cloud degradation slider showing how optical baseline collapses while AgriFusionNet maintains crop segmentation integrity.
- **🧠 AI Model Comparison**: Side-by-side predictions for Optical Baseline, SAR Baseline, and AgriFusionNet with pixel-level error and recovery difference maps.
- **🌾 Precision Agriculture Analytics**: Dynamic NDVI vegetation health maps, SAR volumetric canopy moisture proxies, and automated parcel acreage calculations.
- **📊 Research Benchmarks & Degradation Curves**: Live evaluation metrics and all-weather stress-test curves.

---

## Command-Line Pipeline Commands

### Train Models
- **Train All Models** (Optical Baseline, SAR Baseline, AgriFusionNet):
  ```bash
  python -m src.training.train_all --epochs 5 --batch-size 8
  ```
- **Train AgriFusionNet Only**:
  ```bash
  python -m src.training.train_fusion --epochs 20 --batch-size 8 --fusion-mechanism cross_attention_transformer
  ```

### Run Benchmark & Stress-Testing Suite
```bash
python -m src.evaluation.benchmark
```

### Run Automated Unit Tests
```bash
pytest tests/ -v
```
