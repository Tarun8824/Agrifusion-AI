"""End-to-End Execution and Demonstration Script for AgriFusionAI.

Academic Capstone Module: AgriFusionAI
Author: AgriFusionAI Team
"""

import sys
import time
from pathlib import Path

# Ensure UTF-8 output encoding on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import pandas as pd
import torch

from app.utils import (
    CLASS_PALETTE,
    compute_ndvi,
    compute_patch_accuracy,
    load_models,
    predict_patch,
    simulate_cloud_cover_np,
)
from src.data_pipeline.dataset import DEFAULT_ESA_MAPPING
from src.evaluation.metrics import CLASS_NAMES, SegmentationMetrics


def main():
    print("=" * 80)
    print("🌾 AGRIFUSION-AI: OPTICAL-SAR MULTI-MODAL DEEP LEARNING EXECUTION DEMO")
    print("=" * 80)

    # 1. System & Environment Check
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[1/5] HARDWARE & ENVIRONMENT:")
    print(f"  • PyTorch Version:   {torch.__version__}")
    print(f"  • Execution Device:  {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU Host'})")
    print(f"  • Project Directory: {Path('.').resolve()}")

    # 2. Checkpoints Verification
    ckpt_dir = Path("checkpoints")
    models_info = {
        "Optical Baseline (U-Net)": ckpt_dir / "Optical_UNet_Baseline_best.pt",
        "SAR Baseline (U-Net)": ckpt_dir / "SAR_UNet_Baseline_best.pt",
        "AgriFusionNet (Cross-Attention)": ckpt_dir / "AgriFusionNet_best.pt",
    }
    print(f"\n[2/5] MODEL CHECKPOINTS:")
    for name, path in models_info.items():
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  ✓ {name:32s} [{size_mb:.1f} MB] -> {path}")
        else:
            print(f"  ✗ {name:32s} [MISSING] -> {path}")

    # 3. Load Trained Models
    print(f"\n[3/5] LOADING MODELS INTO {device.type.upper()} MEMORY...")
    models = load_models(checkpoint_dir=str(ckpt_dir), device_name=device.type)
    for k, m in models.items():
        params = sum(p.numel() for p in m.parameters())
        print(f"  • Loaded {k.upper():7s} Model: {params:,} parameters")

    # 4. Load Test Dataset Partition
    manifest_path = Path("data/processed/manifest.csv")
    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"\n[4/5] BENCHMARK DATASET:")
    print(f"  • Total 128x128 Patches: {len(df)}")
    print(f"  • Train: {len(df[df['split'] == 'train'])} | Val: {len(df[df['split'] == 'val'])} | Test: {len(test_df)}")

    # 5. Live Multi-Modal Inference on Sample Test Tile
    sample = test_df.iloc[0]
    patch_id = sample["global_patch_id"]
    print(f"\n[5/5] EXECUTING LIVE INFERENCE ON UNSEEN TEST PATCH [{patch_id}]:")

    opt_raw = np.load(sample["optical_path"]).astype(np.float32)
    sar_raw = np.load(sample["sar_path"]).astype(np.float32)
    lbl_raw = np.load(sample["label_path"]).astype(np.int64)

    # Remap ground truth
    lut = np.zeros(101, dtype=np.int64)
    for k, v in DEFAULT_ESA_MAPPING.items():
        if k < len(lut):
            lut[k] = v
    gt = lut[np.clip(lbl_raw, 0, 100)]

    # --- Scenario A: Clear-Sky Conditions ---
    start_t = time.perf_counter()
    preds_clear = predict_patch(models, opt_raw, sar_raw, device)
    infer_time_ms = (time.perf_counter() - start_t) * 1000.0

    acc_opt_clear = compute_patch_accuracy(preds_clear["optical"], gt)
    acc_sar_clear = compute_patch_accuracy(preds_clear["sar"], gt)
    acc_fusion_clear = compute_patch_accuracy(preds_clear["fusion"], gt)

    print("\n  " + "-" * 72)
    print(f"  SCENARIO A: CLEAR-SKY CONDITIONS (0% Cloud Cover) [Inference: {infer_time_ms:.1f} ms]")
    print("  " + "-" * 72)
    print(f"  • Optical Baseline (Sentinel-2 4-Band):   {acc_opt_clear:.2f}% Accuracy")
    print(f"  • SAR Baseline (Sentinel-1 Dual-Pol):     {acc_sar_clear:.2f}% Accuracy")
    print(f"  • AgriFusionNet (Multi-Modal Fusion):     {acc_fusion_clear:.2f}% Accuracy  🏆 (+{acc_fusion_clear - acc_opt_clear:.2f}% advantage)")

    # --- Scenario B: Extreme Cloud Obscuration (75% Monsoonal Clouds) ---
    opt_cloudy = simulate_cloud_cover_np(opt_raw, cloud_pct=75.0)
    preds_cloudy = predict_patch(models, opt_cloudy, sar_raw, device)

    acc_opt_cloudy = compute_patch_accuracy(preds_cloudy["optical"], gt)
    acc_sar_cloudy = compute_patch_accuracy(preds_cloudy["sar"], gt)
    acc_fusion_cloudy = compute_patch_accuracy(preds_cloudy["fusion"], gt)

    print("\n  " + "-" * 72)
    print(f"  SCENARIO B: ADVERSE WEATHER STRESS-TEST (75% Cloud Obscuration)")
    print("  " + "-" * 72)
    print(f"  • Optical Baseline (Sentinel-2 4-Band):   {acc_opt_cloudy:.2f}% Accuracy  🔻 (Severe -{acc_opt_clear - acc_opt_cloudy:.1f}% degradation)")
    print(f"  • SAR Baseline (Sentinel-1 Dual-Pol):     {acc_sar_cloudy:.2f}% Accuracy  🛡️ (Immune to cloud)")
    print(f"  • AgriFusionNet (Multi-Modal Fusion):     {acc_fusion_cloudy:.2f}% Accuracy  ✨ (Maintains {acc_fusion_cloudy:.1f}% via radar)")

    # Pixels rescued by SAR fusion
    opt_err = preds_cloudy["optical"] != gt
    fus_ok = preds_cloudy["fusion"] == gt
    rescued = int(np.sum(opt_err & fus_ok & (gt != 0)))
    print(f"  • Pixels Rescued by SAR Fusion from Cloud Blindness: {rescued:,} / {gt.size:,} pixels ({rescued/gt.size*100:.1f}%)")

    # --- Precision Agriculture Agronomic Intelligence ---
    ndvi = compute_ndvi(opt_raw)
    sar_ratio = sar_raw[0] - sar_raw[1]

    print("\n  " + "-" * 72)
    print(f"  AGRONOMIC PARCEL INTELLIGENCE & ACREAGE BREAKDOWN")
    print("  " + "-" * 72)
    print(f"  • Parcel Mean NDVI:             {float(np.mean(ndvi)):.3f} (Crop vegetative vigor)")
    print(f"  • Radar Cross-Ratio (VV - VH):  {float(np.mean(sar_ratio)):.2f} dB (Canopy roughness & moisture proxy)")

    # Class distribution
    print("\n  Classification Breakdown across Parcel:")
    for cid, meta in CLASS_PALETTE.items():
        if cid == 0:
            continue
        cnt = int(np.sum(preds_clear["fusion"] == cid))
        if cnt > 0:
            ha = (cnt * 100) / 10000.0
            acres = ha * 2.47105
            pct = (cnt / gt.size) * 100.0
            bar = "█" * int(pct / 4)
            print(f"    {meta['name']:18s} | {pct:5.1f}% | {ha:6.2f} Ha ({acres:6.2f} Ac) | {bar}")

    print("\n" + "=" * 80)
    print("🌐 INTERACTIVE STREAMLIT FRONTEND:")
    print("  The web application is active and running at:")
    print("  👉 http://localhost:8501")
    print("=" * 80)


if __name__ == "__main__":
    main()
