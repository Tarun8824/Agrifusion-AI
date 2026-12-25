"""Generate high-resolution visual preview figures for AgriFusionAI.

Academic Capstone Module: AgriFusionAI
Author: AgriFusionAI Team
"""

import os
from pathlib import Path
import sys

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Configure UTF-8 encoding on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from app.utils import (
    CLASS_PALETTE,
    compute_ndvi,
    compute_patch_accuracy,
    load_models,
    predict_patch,
    render_optical_rgb,
    render_sar_composite,
    render_segmentation_rgb,
    simulate_cloud_cover_np,
)
from src.data_pipeline.dataset import DEFAULT_ESA_MAPPING


def generate_all_previews(output_dir: str = "reports"):
    out_path = Path(output_dir)
    out_path.mkdir(exist_ok=True, parents=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Preview] Using compute device: {device}")

    # Load dataset manifest
    manifest_path = Path("data/processed/manifest.csv")
    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    sample = test_df.iloc[0]
    patch_id = sample["global_patch_id"]

    # Load patch
    opt_raw = np.load(sample["optical_path"]).astype(np.float32)
    sar_raw = np.load(sample["sar_path"]).astype(np.float32)
    lbl_raw = np.load(sample["label_path"]).astype(np.int64)

    lut = np.zeros(101, dtype=np.int64)
    for k, v in DEFAULT_ESA_MAPPING.items():
        if k < len(lut):
            lut[k] = v
    gt = lut[np.clip(lbl_raw, 0, 100)]

    # Load models
    models = load_models(device_name=device.type)

    # 1. Generate Sensor Feeds Preview
    print("[Preview] Generating Sensor Feeds Preview...")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), facecolor="#0b0f19")
    img_true = render_optical_rgb(opt_raw, false_color=False)
    img_false = render_optical_rgb(opt_raw, false_color=True)
    img_sar = render_sar_composite(sar_raw)
    img_gt = render_segmentation_rgb(gt)

    panels = [
        ("1. Optical True Color (RGB)", img_true, "Bands: B4, B3, B2"),
        ("2. False Color Infrared (CIR)", img_false, "Bands: B8, B4, B3"),
        ("3. Sentinel-1 SAR Dual-Pol", img_sar, "Composite: VV, VH, Ratio"),
        ("4. ESA WorldCover Ground Truth", img_gt, "10m Benchmark Classes"),
    ]

    for ax, (title, img, sub) in zip(axes, panels):
        ax.set_facecolor("#111827")
        ax.imshow(img)
        ax.set_title(title, color="#f9fafb", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel(sub, color="#9ca3af", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(f"AgriFusionAI: Multi-Modal Satellite Sensor Feeds [{patch_id}]", color="#10b981", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    feed_path = out_path / "preview_sensor_feeds.png"
    plt.savefig(feed_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Clear Sky vs Cloud Obscuration Segmentation
    print("[Preview] Generating Segmentation & Cloud Stress-Test Preview...")
    preds_clear = predict_patch(models, opt_raw, sar_raw, device)
    acc_opt_c = compute_patch_accuracy(preds_clear["optical"], gt)
    acc_sar_c = compute_patch_accuracy(preds_clear["sar"], gt)
    acc_fus_c = compute_patch_accuracy(preds_clear["fusion"], gt)

    opt_cloudy = simulate_cloud_cover_np(opt_raw, cloud_pct=70.0)
    preds_cloudy = predict_patch(models, opt_cloudy, sar_raw, device)
    acc_opt_cl = compute_patch_accuracy(preds_cloudy["optical"], gt)
    acc_sar_cl = compute_patch_accuracy(preds_cloudy["sar"], gt)
    acc_fus_cl = compute_patch_accuracy(preds_cloudy["fusion"], gt)

    opt_err = preds_cloudy["optical"] != gt
    fusion_ok = preds_cloudy["fusion"] == gt
    recovered = opt_err & fusion_ok & (gt != 0)

    diff_img = np.zeros((128, 128, 3), dtype=np.uint8)
    diff_img[recovered] = [16, 185, 129]     # Emerald green: rescued pixels
    diff_img[~recovered & opt_err] = [239, 68, 68]  # Red: optical errors
    diff_img[~opt_err] = [30, 41, 59]       # Slate: already correct

    fig, axes = plt.subplots(2, 4, figsize=(16, 9.2), facecolor="#0b0f19")

    # Row 1: Clear Sky
    axes[0, 0].imshow(render_optical_rgb(opt_raw))
    axes[0, 0].set_title("Optical RGB (Clear Sky)", color="#60a5fa", fontsize=10, fontweight="bold", pad=8)
    axes[0, 1].imshow(render_segmentation_rgb(preds_clear["optical"]))
    axes[0, 1].set_title(f"Optical Baseline (Acc: {acc_opt_c:.1f}%)", color="#60a5fa", fontsize=10, pad=8)
    axes[0, 2].imshow(render_segmentation_rgb(preds_clear["sar"]))
    axes[0, 2].set_title(f"SAR Baseline (Acc: {acc_sar_c:.1f}%)", color="#fbbf24", fontsize=10, pad=8)
    axes[0, 3].imshow(render_segmentation_rgb(preds_clear["fusion"]))
    axes[0, 3].set_title(f"AgriFusionNet (Acc: {acc_fus_c:.1f}%) [Best]", color="#34d399", fontsize=10, fontweight="bold", pad=8)

    # Row 2: 70% Cloud Cover
    axes[1, 0].imshow(render_optical_rgb(opt_cloudy))
    axes[1, 0].set_title("Optical RGB (70% Cloud Cover)", color="#ef4444", fontsize=10, fontweight="bold", pad=8)
    axes[1, 1].imshow(render_segmentation_rgb(preds_cloudy["optical"]))
    axes[1, 1].set_title(f"Optical Baseline (Acc: {acc_opt_cl:.1f}%) [Degraded]", color="#ef4444", fontsize=10, pad=8)
    axes[1, 2].imshow(render_segmentation_rgb(preds_cloudy["sar"]))
    axes[1, 2].set_title(f"SAR Baseline (Acc: {acc_sar_cl:.1f}%) [Immune]", color="#fbbf24", fontsize=10, pad=8)
    axes[1, 3].imshow(diff_img)
    rescued_count = int(np.sum(recovered))
    axes[1, 3].set_title(f"Rescued Pixels: {rescued_count:,} px ({rescued_count/gt.size*100:.1f}%)", color="#34d399", fontsize=10, fontweight="bold", pad=8)

    for r in range(2):
        for c in range(4):
            axes[r, c].set_facecolor("#111827")
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.suptitle("AgriFusionAI: All-Weather Semantic Segmentation Stress-Test", color="#10b981", fontsize=14, fontweight="bold", y=0.98)
    plt.subplots_adjust(hspace=0.25, wspace=0.08)
    plt.tight_layout()
    seg_path = out_path / "preview_all_weather_segmentation.png"
    plt.savefig(seg_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 3. Precision Agriculture Analytics
    print("[Preview] Generating Precision Agriculture Analytics Preview...")
    ndvi = compute_ndvi(opt_raw)
    sar_ratio = sar_raw[0] - sar_raw[1]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="#0b0f19")
    im0 = axes[0].imshow(ndvi, cmap="RdYlGn", vmin=-0.1, vmax=0.8)
    axes[0].set_title(f"Canopy NDVI (Mean: {np.mean(ndvi):.3f})", color="#f9fafb", fontsize=11, fontweight="bold")
    cbar0 = plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cbar0.ax.tick_params(colors="#9ca3af")
    cbar0.set_label("NDVI", color="#f9fafb")
    axes[0].axis("off")

    im1 = axes[1].imshow(sar_ratio, cmap="viridis")
    axes[1].set_title("SAR Polarimetric Ratio (VV - VH dB)", color="#f9fafb", fontsize=11, fontweight="bold")
    cbar1 = plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cbar1.ax.tick_params(colors="#9ca3af")
    cbar1.set_label("Backscatter (dB)", color="#f9fafb")
    axes[1].axis("off")

    # Acreage Breakdown Bar Chart
    classes = []
    acres = []
    colors = []
    for cid, meta in CLASS_PALETTE.items():
        if cid == 0:
            continue
        cnt = int(np.sum(preds_clear["fusion"] == cid))
        if cnt > 0:
            classes.append(meta["name"])
            acres.append((cnt * 100 / 10000.0) * 2.47105)
            colors.append(meta["hex"])

    axes[2].set_facecolor("#111827")
    bars = axes[2].barh(classes, acres, color=colors, edgecolor="none", height=0.6)
    axes[2].set_xlabel("Cultivated Area (Acres)", color="#f9fafb", fontsize=10)
    axes[2].set_title("Parcel Acreage Breakdown", color="#f9fafb", fontsize=11, fontweight="bold")
    axes[2].tick_params(colors="#9ca3af")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)
    axes[2].spines["bottom"].set_color("#374151")
    axes[2].spines["left"].set_color("#374151")
    for bar in bars:
        w = bar.get_width()
        axes[2].text(w + 1, bar.get_y() + bar.get_height() / 2, f"{w:.1f} Ac", va="center", color="#f9fafb", fontsize=9)

    plt.suptitle(f"AgriFusionAI: Precision Agronomic Intelligence [{patch_id}]", color="#10b981", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    agri_path = out_path / "preview_precision_agriculture.png"
    plt.savefig(agri_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 4. Capstone Benchmark Dashboard Preview
    print("[Preview] Generating Benchmark Dashboard Preview...")
    bench_path = out_path / "preview_benchmark_dashboard.png"
    cloud_csv = Path("reports/benchmark_cloud_degradation.csv")
    clear_csv = Path("reports/benchmark_clear_sky.csv")

    if cloud_csv.exists() and clear_csv.exists():
        df_cloud = pd.read_csv(cloud_csv)
        df_clear = pd.read_csv(clear_csv)

        fig, (ax_bar, ax_curve) = plt.subplots(1, 2, figsize=(16, 5.2), facecolor="#0b0f19")

        # Left: Clear Sky Comparison Bar Chart
        ax_bar.set_facecolor("#111827")
        models_display = ["Optical Baseline", "SAR Baseline", "AgriFusionNet"]
        accs = df_clear["Overall Accuracy (%)"].values
        ious = df_clear["Mean IoU (%)"].values
        x = np.arange(len(models_display))
        w = 0.35

        b1 = ax_bar.bar(x - w/2, accs, width=w, label="Overall Accuracy (%)", color="#3b82f6", edgecolor="none")
        b2 = ax_bar.bar(x + w/2, ious, width=w, label="Mean IoU (%)", color="#10b981", edgecolor="none")

        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(models_display, color="#f9fafb", fontsize=10, fontweight="bold")
        ax_bar.set_ylabel("Score (%)", color="#f9fafb", fontsize=10)
        ax_bar.set_title("Clear-Sky Benchmark Performance", color="#f9fafb", fontsize=12, fontweight="bold")
        ax_bar.tick_params(colors="#9ca3af")
        ax_bar.set_ylim(0, 105)
        ax_bar.legend(facecolor="#1e293b", edgecolor="none", labelcolor="#f9fafb")
        ax_bar.grid(True, linestyle="--", alpha=0.2, color="#374151")

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", color="#f9fafb", fontsize=9, fontweight="bold")

        # Right: Cloud Degradation Curve
        ax_curve.set_facecolor("#111827")
        pivot_m = df_cloud.pivot(index="Cloud_Cover_Pct", columns="Model", values="Mean_IoU_Pct")

        ax_curve.plot(pivot_m.index, pivot_m.get("Optical_Baseline", []), marker="o", markersize=7, color="#3b82f6", linewidth=2.5, label="Optical Baseline (U-Net)")
        ax_curve.plot(pivot_m.index, pivot_m.get("SAR_Baseline", []), marker="s", markersize=7, color="#f59e0b", linewidth=2.5, label="SAR Baseline (U-Net)")
        ax_curve.plot(pivot_m.index, pivot_m.get("AgriFusionNet", []), marker="^", markersize=8, color="#10b981", linewidth=3.0, label="AgriFusionNet (Ours)")

        ax_curve.set_xlabel("Optical Cloud Cover Obscuration (%)", color="#f9fafb", fontsize=11)
        ax_curve.set_ylabel("Mean IoU (%)", color="#f9fafb", fontsize=11)
        ax_curve.set_title("All-Weather Stress-Test: Mean IoU vs Cloud Cover", color="#f9fafb", fontsize=12, fontweight="bold")
        ax_curve.grid(True, linestyle="--", alpha=0.3, color="#374151")
        ax_curve.tick_params(colors="#9ca3af")
        ax_curve.legend(facecolor="#1e293b", edgecolor="none", labelcolor="#f9fafb")

        plt.suptitle("AgriFusionAI: Quantitative Academic Research Benchmarks", color="#10b981", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(bench_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

    import shutil
    for conv_id in ["db2f260f-0e3b-4e95-a448-bf8f37ca1d90", "74e381fa-5966-4a71-af57-a8d591a12414"]:
        artifact_dir = Path(rf"C:\Users\abhib\.gemini\antigravity-ide\brain\{conv_id}")
        if artifact_dir.exists():
            for p in out_path.glob("preview_*.png"):
                shutil.copy(p, artifact_dir / p.name)

    print(f"✓ All visual previews successfully generated in '{out_path.resolve()}'")
    return [feed_path, seg_path, agri_path, bench_path]


if __name__ == "__main__":
    generate_all_previews()
