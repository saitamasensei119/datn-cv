"""
Script tự động vẽ 4 bộ biểu đồ chất lượng cao (300 DPI) phục vụ báo cáo ĐATN
từ các file `test_metrics_best_miou5.json` trên Server GPU (/home/work2/datct/experiments):

  1. fig1_grouped_inputs_comparison.png    : Biểu đồ cột nhóm so sánh các đầu vào trên 4 kiến trúc
                                             (mIoU_5, Building IoU, Building BIoU 5px).
  2. fig2_accuracy_vs_efficiency.png       : Biểu đồ phân tán đánh đổi Độ chính xác vs Chi phí
                                             (Params vs mIoU_5 & Thời gian train vs mBIoU_5).
  3. fig3_per_class_iou_comparison.png     : Biểu đồ cột IoU chi tiết 5 lớp chính ISPRS
                                             (4 đầu vào trên ConvNeXt V2-Tiny & 4 kiến trúc trên RGB+nDSM).
  4. fig4_confusion_matrix_rgb_vs_ndsm.png : Ma trận nhầm lẫn chuẩn hóa 6x6 (%) đối chiếu
                                             Chỉ RGB vs RGB + nDSM (tô nổi cặp Building↔Imp & Tree↔LowVeg).

Cách chạy trên Server:
    python scripts/generate_report_charts.py \
      --exp_root /home/work2/datct/experiments \
      --out_dir /home/work2/datct/experiments/report_charts_all4
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# Bản đồ tên thư mục thực nghiệm chuẩn trên Server cho 4 kiến trúc x 5 chế độ đầu vào
MODEL_REGISTRY: Dict[str, Dict[str, Optional[str]]] = {
    "U-Net / Dual-UNet\n(ResNet-34)": {
        "rgb": "unet_r34_rgb_baseline",
        "dsm": "unet_r34_rgb_dsm_ep100",
        "gt_ndsm": "unet_r34_rgb_ndsm_ep100",
        "gt_eval_pred": "unet_r34_rgb_ndsm_ep100_pred_ndsm",
        "pred_ndsm": "unet_r34_rgb_pred_ndsm_ep100",
    },
    "SegFormer\n(MiT-B2)": {
        "rgb": "segformer_mit_b2_rgb_ep100",
        "dsm": "segformer_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "segformer_mit_b2_rgb_ndsm_ep100",
        "gt_eval_pred": "segformer_mit_b2_rgb_ndsm_ep100_pred_ndsm",
        "pred_ndsm": "segformer_mit_b2_rgb_pred_ndsm_ep100",
    },
    "ConvNeXt V2-Tiny\n(UPerNet)": {
        "rgb": "convnextv2_tiny_upernet_rgb_ep100",
        "dsm": "convnextv2_tiny_upernet_rgb_dsm_ep100",
        "gt_ndsm": "convnextv2_tiny_upernet_rgb_ndsm_ep100",
        "gt_eval_pred": "convnextv2_tiny_upernet_gt_ndsm_eval_on_pred_ndsm",
        "pred_ndsm": "convnextv2_tiny_upernet_rgb_pred_ndsm_ep100",
    },
    "CMX\n(MiT-B2 Dual)": {
        "rgb": None,  # CMX là kiến trúc song nhánh đa phương thức (dùng chung baseline RGB với SegFormer MiT-B2)
        "dsm": "cmx_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "cmx_mit_b2_rgb_ndsm_ep100",
        "gt_eval_pred": "cmx_mit_b2_rgb_ndsm_ep100_eval_pred_ndsm",
        "pred_ndsm": "cmx_mit_b2_rgb_pred_ndsm_ep100",
    },
}

INPUT_SPECS: List[Tuple[str, str, str]] = [
    ("rgb", "Chỉ RGB", "#7f8c8d"),
    ("dsm", "RGB + DSM", "#3498db"),
    ("gt_ndsm", "RGB + GT nDSM", "#27ae60"),
    ("gt_eval_pred", "Train GT → Test Pred", "#f39c12"),
    ("pred_ndsm", "Train Pred → Test Pred", "#9b59b6"),
]

ARCH_COLORS: Dict[str, str] = {
    "U-Net / Dual-UNet\n(ResNet-34)": "#1f77b4",
    "SegFormer\n(MiT-B2)": "#ff7f0e",
    "ConvNeXt V2-Tiny\n(UPerNet)": "#2ca02c",
    "CMX\n(MiT-B2 Dual)": "#d62728",
}

ARCH_SHORT: Dict[str, str] = {
    "U-Net / Dual-UNet\n(ResNet-34)": "U-Net R34",
    "SegFormer\n(MiT-B2)": "SegFormer B2",
    "ConvNeXt V2-Tiny\n(UPerNet)": "ConvNeXtV2-T",
    "CMX\n(MiT-B2 Dual)": "CMX MiT-B2",
}

CLASS_NAMES_5 = ["Impervious", "Building", "Low Veg", "Tree", "Car"]
CLASS_NAMES_6 = ["Impervious", "Building", "Low Veg", "Tree", "Car", "Clutter"]


def load_all_metrics(exp_root: Path) -> Dict[str, Dict[str, Optional[dict]]]:
    """Nạp toàn bộ file test_metrics_best_miou5.json theo bảng đăng ký; báo lỗi nếu thiếu bất kỳ file nào."""
    loaded: Dict[str, Dict[str, Optional[dict]]] = {}
    missing: List[str] = []

    for arch_label, inp_map in MODEL_REGISTRY.items():
        loaded[arch_label] = {}
        for inp_key, folder_name in inp_map.items():
            if folder_name is None:
                loaded[arch_label][inp_key] = None
                continue
            f = exp_root / folder_name / "test_metrics_best_miou5.json"
            if not f.exists():
                missing.append(str(f))
                loaded[arch_label][inp_key] = None
                continue
            loaded[arch_label][inp_key] = json.loads(f.read_text(encoding="utf-8"))

    if missing:
        print("[ERROR] Thiếu file test_metrics_best_miou5.json tại các đường dẫn sau:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        sys.exit(1)

    return loaded


def get_metric(data: dict, key: str) -> float:
    pc = {c["class_id"]: c for c in data.get("per_class", [])}
    if key == "miou5":
        return float(data["mIoU_5_foreground_classes"])
    if key == "mbiou5":
        return float(data["mBIoU_5_foreground_classes"])
    if key == "bld_iou":
        return float(data.get("building_iou", pc[1]["iou"]))
    if key == "bld_biou":
        return float(data.get("building_biou", pc[1]["biou"]))
    if key.startswith("cls_"):
        cid = int(key.split("_")[1])
        return float(pc[cid]["iou"])
    raise KeyError(key)


# ---------------------------------------------------------------------------
# BIỂU ĐỒ 1: CỘT NHÓM SO SÁNH 5 CHẾ ĐỘ ĐẦU VÀO TRÊN 4 KIẾN TRÚC
# ---------------------------------------------------------------------------
def plot_fig1_grouped_inputs(metrics: Dict[str, Dict[str, Optional[dict]]], out_path: Path):
    arches = list(MODEL_REGISTRY.keys())
    panel_specs = [
        ("miou5", "mIoU 5 lớp chính ISPRS (%)", (79.8, 83.1)),
        ("bld_iou", "Building IoU (%)", (89.5, 94.1)),
        ("bld_biou", "Building BIoU — dải biên 5px (%)", (28.5, 35.4)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.2))
    bar_w = 0.155

    for ax, (m_key, title, ylim) in zip(axes, panel_specs):
        x_base = np.arange(len(arches))
        for a_idx, arch in enumerate(arches):
            present = [(k, lbl, col) for (k, lbl, col) in INPUT_SPECS if metrics[arch][k] is not None]
            n_bars = len(present)
            offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * (bar_w + 0.01)

            for offset, (inp_key, _, color) in zip(offsets, present):
                val = get_metric(metrics[arch][inp_key], m_key)
                xpos = x_base[a_idx] + offset
                ax.bar(xpos, val, width=bar_w, color=color, edgecolor="black", linewidth=0.5, zorder=3)
                ax.text(
                    xpos,
                    val + (ylim[1] - ylim[0]) * 0.015,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    rotation=90,
                )

        ax.set_title(title, fontsize=12.0, fontweight="bold", pad=10)
        ax.set_xticks(x_base)
        ax.set_xticklabels(arches, fontsize=9.5, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(facecolor=col, edgecolor="black", linewidth=0.6, label=lbl)
        for (_, lbl, col) in INPUT_SPECS
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        fontsize=10.0,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "So sánh hiệu năng 4 kiến trúc theo các cấu hình đầu vào (Tập Test ISPRS Potsdam — 14 bình đồ)",
        fontsize=14.0,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.04, right=0.99, top=0.86, bottom=0.19, wspace=0.14)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Biểu đồ 1 -> {out_path}")


# ---------------------------------------------------------------------------
# BIỂU ĐỒ 2: ĐÁNH ĐỔI ĐỘ CHÍNH XÁC VS CHI PHÍ (PARAMS & THỜI GIAN HUẤN LUYỆN)
# ---------------------------------------------------------------------------
def plot_fig2_tradeoff(metrics: Dict[str, Dict[str, Optional[dict]]], out_path: Path):
    marker_map = {
        "rgb": ("o", "Chỉ RGB"),
        "dsm": ("s", "RGB + DSM"),
        "gt_ndsm": ("*", "RGB + GT nDSM"),
        "pred_ndsm": ("D", "Train Pred → Test Pred"),
    }
    size_map = {"rgb": 95, "dsm": 95, "gt_ndsm": 210, "pred_ndsm": 85}

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.4))

    # Các điểm thực nghiệm có huấn luyện (loại bản eval_only trùng điểm train)
    plot_keys = ["rgb", "dsm", "gt_ndsm", "pred_ndsm"]

    # Offset nhãn thủ công nhẹ cho các điểm GT nDSM & RGB để không đè chữ
    label_offsets_left = {
        ("U-Net / Dual-UNet\n(ResNet-34)", "rgb"): (0, -16),
        ("U-Net / Dual-UNet\n(ResNet-34)", "gt_ndsm"): (0, 12),
        ("SegFormer\n(MiT-B2)", "rgb"): (0, -16),
        ("SegFormer\n(MiT-B2)", "gt_ndsm"): (0, 12),
        ("ConvNeXt V2-Tiny\n(UPerNet)", "rgb"): (0, -16),
        ("ConvNeXt V2-Tiny\n(UPerNet)", "gt_ndsm"): (0, 12),
        ("CMX\n(MiT-B2 Dual)", "gt_ndsm"): (-10, 12),
    }
    label_offsets_right = {
        ("U-Net / Dual-UNet\n(ResNet-34)", "rgb"): (6, -15),
        ("U-Net / Dual-UNet\n(ResNet-34)", "gt_ndsm"): (8, 10),
        ("SegFormer\n(MiT-B2)", "rgb"): (8, -15),
        ("SegFormer\n(MiT-B2)", "gt_ndsm"): (-4, 11),
        ("ConvNeXt V2-Tiny\n(UPerNet)", "rgb"): (8, -15),
        ("ConvNeXt V2-Tiny\n(UPerNet)", "gt_ndsm"): (-10, 11),
        ("CMX\n(MiT-B2 Dual)", "gt_ndsm"): (-28, 11),
    }

    for arch, inp_map in metrics.items():
        col = ARCH_COLORS[arch]
        short = ARCH_SHORT[arch]

        # Vẽ đường nối nhẹ RGB -> DSM -> GT nDSM của cùng 1 kiến trúc
        chain_x1, chain_y1, chain_x2, chain_y2 = [], [], [], []
        for k in ["rgb", "dsm", "gt_ndsm"]:
            d = inp_map[k]
            if d is None:
                continue
            eff = d.get("efficiency") or {}
            chain_x1.append(eff.get("total_params_m", 0.0))
            chain_y1.append(get_metric(d, "miou5"))
            chain_x2.append(eff.get("total_train_time_hours", 0.0))
            chain_y2.append(get_metric(d, "mbiou5"))
        if len(chain_x1) >= 2:
            axes[0].plot(chain_x1, chain_y1, color=col, linestyle=":", linewidth=1.2, alpha=0.65, zorder=2)
            axes[1].plot(chain_x2, chain_y2, color=col, linestyle=":", linewidth=1.2, alpha=0.65, zorder=2)

        for k in plot_keys:
            d = inp_map[k]
            if d is None:
                continue
            eff = d.get("efficiency") or {}
            params_m = float(eff.get("total_params_m", 0.0))
            train_h = float(eff.get("total_train_time_hours", 0.0))
            vram_gb = float(eff.get("train_peak_vram_allocated_mb", 0.0)) / 1024.0
            miou5 = get_metric(d, "miou5")
            mbiou5 = get_metric(d, "mbiou5")
            mk, _ = marker_map[k]
            sz = size_map[k]

            axes[0].scatter(params_m, miou5, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
            axes[1].scatter(train_h, mbiou5, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)

            if k in ("rgb", "gt_ndsm"):
                tag = f"{short}\n({'RGB' if k == 'rgb' else 'nDSM'}: {miou5:.2f}%)"
                dx, dy = label_offsets_left.get((arch, k), (0, 10))
                axes[0].annotate(
                    tag,
                    (params_m, miou5),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.2,
                    fontweight="bold" if k == "gt_ndsm" else "normal",
                    color=col,
                )

                tag2 = f"{short} ({vram_gb:.1f}GB)\n{'RGB' if k == 'rgb' else 'nDSM'}: {mbiou5:.2f}%"
                dx2, dy2 = label_offsets_right.get((arch, k), (0, 10))
                axes[1].annotate(
                    tag2,
                    (train_h, mbiou5),
                    xytext=(dx2, dy2),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.0,
                    fontweight="bold" if k == "gt_ndsm" else "normal",
                    color=col,
                )

    axes[0].set_title("(a) Quy mô tham số vs Độ chính xác vùng (mIoU_5)", fontsize=12.0, fontweight="bold", pad=10)
    axes[0].set_xlabel("Tổng số tham số (Triệu — Params M)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Test mIoU 5 lớp chính ISPRS (%)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlim(20, 74)
    axes[0].set_ylim(80.1, 82.95)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].set_title("(b) Thời gian huấn luyện (100 ep) vs Độ sắc nét đường viền (mBIoU_5)", fontsize=12.0, fontweight="bold", pad=10)
    axes[1].set_xlabel("Tổng thời gian huấn luyện 100 Epochs (Giờ GPU)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Test mBIoU 5 lớp chính — dải biên 5px (%)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlim(0.70, 2.48)
    axes[1].set_ylim(31.9, 35.3)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Legend kép: màu = Kiến trúc, hình dạng = Đầu vào
    arch_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="black", markersize=9, label=ARCH_SHORT[a])
        for a, c in ARCH_COLORS.items()
    ]
    input_handles = [
        plt.Line2D([0], [0], marker=mk, color="w", markerfacecolor="#555555", markeredgecolor="black", markersize=9 if mk != "*" else 12, label=lbl)
        for mk, lbl in marker_map.values()
    ]
    fig.legend(
        handles=arch_handles + input_handles,
        loc="lower center",
        ncol=4,
        fontsize=9.5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Phân tích đánh đổi giữa Độ chính xác phân đoạn và Chi phí tính toán (100 Epochs — ISPRS Potsdam)",
        fontsize=14.0,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.19, wspace=0.16)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Biểu đồ 2 -> {out_path}")


# ---------------------------------------------------------------------------
# BIỂU ĐỒ 3: IOUs CHI TIẾT 5 LỚP CHÍNH ISPRS
# ---------------------------------------------------------------------------
def plot_fig3_per_class_iou(metrics: Dict[str, Dict[str, Optional[dict]]], out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.0))
    x = np.arange(len(CLASS_NAMES_5))

    # Panel (a): 4 đầu vào trên ConvNeXt V2-Tiny
    ax = axes[0]
    arch_ref = "ConvNeXt V2-Tiny\n(UPerNet)"
    sub_inputs = [
        ("rgb", "Chỉ RGB", "#7f8c8d"),
        ("dsm", "RGB + DSM", "#3498db"),
        ("gt_ndsm", "RGB + GT nDSM", "#27ae60"),
        ("gt_eval_pred", "Train GT → Test Pred", "#f39c12"),
    ]
    w = 0.19
    for idx, (k, lbl, col) in enumerate(sub_inputs):
        vals = [get_metric(metrics[arch_ref][k], f"cls_{cid}") for cid in range(5)]
        pos = x + (idx - 1.5) * (w + 0.01)
        ax.bar(pos, vals, width=w, color=col, edgecolor="black", linewidth=0.5, label=lbl, zorder=3)
        for px, v in zip(pos, vals):
            ax.text(px, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=90)

    ax.set_title("(a) Tác động của đầu vào theo từng lớp (ConvNeXt V2-Tiny)", fontsize=11.8, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES_5, fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Test IoU (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(68, 97.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): 4 kiến trúc trên cùng đầu vào RGB + GT nDSM
    ax = axes[1]
    arches = list(MODEL_REGISTRY.keys())
    for idx, arch in enumerate(arches):
        vals = [get_metric(metrics[arch]["gt_ndsm"], f"cls_{cid}") for cid in range(5)]
        pos = x + (idx - 1.5) * (w + 0.01)
        ax.bar(pos, vals, width=w, color=ARCH_COLORS[arch], edgecolor="black", linewidth=0.5, label=ARCH_SHORT[arch], zorder=3)
        for px, v in zip(pos, vals):
            ax.text(px, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=90)

    ax.set_title("(b) So sánh 4 kiến trúc theo từng lớp (Đầu vào RGB + GT nDSM)", fontsize=11.8, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES_5, fontsize=10.0, fontweight="bold")
    ax.set_ylabel("Test IoU (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(68, 97.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "So sánh chi tiết IoU của 5 lớp chính ISPRS Potsdam trên tập Test (14 bình đồ)",
        fontsize=14.0,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.10, wspace=0.14)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Biểu đồ 3 -> {out_path}")


# ---------------------------------------------------------------------------
# BIỂU ĐỒ 4: MA TRẬN NHẦM LẪN CHUẨN HÓA (%) — CHỈ RGB VS RGB + nDSM
# ---------------------------------------------------------------------------
def plot_fig4_confusion_matrices(
    metrics: Dict[str, Dict[str, Optional[dict]]],
    arch_key: str,
    out_path: Path,
):
    arch_lookup = {
        "convnextv2": "ConvNeXt V2-Tiny\n(UPerNet)",
        "segformer": "SegFormer\n(MiT-B2)",
        "unet": "U-Net / Dual-UNet\n(ResNet-34)",
    }
    arch_label = arch_lookup[arch_key]
    short = ARCH_SHORT[arch_label]

    d_rgb = metrics[arch_label]["rgb"]
    d_ndsm = metrics[arch_label]["gt_ndsm"]
    cm_rgb = np.array(d_rgb["confusion_matrix"], dtype=np.float64)
    cm_ndsm = np.array(d_ndsm["confusion_matrix"], dtype=np.float64)

    pct_rgb = cm_rgb / np.maximum(cm_rgb.sum(axis=1, keepdims=True), 1.0) * 100.0
    pct_ndsm = cm_ndsm / np.maximum(cm_ndsm.sum(axis=1, keepdims=True), 1.0) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.6))
    pairs = [
        (axes[0], pct_rgb, f"{short} — Chỉ RGB (mIoU_5 = {get_metric(d_rgb, 'miou5'):.2f}%)"),
        (axes[1], pct_ndsm, f"{short} — RGB + GT nDSM (mIoU_5 = {get_metric(d_ndsm, 'miou5'):.2f}%)"),
    ]

    # Các ô nhầm trọng tâm cần đóng khung nhấn mạnh: (row=GT, col=Pred)
    # Building(1) <-> Impervious(0) và Tree(3) <-> LowVeg(2)
    highlight_cells = [(1, 0), (0, 1), (3, 2), (2, 3)]

    im_last = None
    for ax, mat, title in pairs:
        im_last = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_title(title, fontsize=11.8, fontweight="bold", pad=10)
        ax.set_xticks(np.arange(6))
        ax.set_yticks(np.arange(6))
        ax.set_xticklabels(CLASS_NAMES_6, rotation=30, ha="right", fontsize=9.5, fontweight="bold")
        ax.set_yticklabels(CLASS_NAMES_6, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Lớp dự đoán (Predicted)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Nhãn thực tế (Ground Truth)", fontsize=10.5, fontweight="bold")

        for r in range(6):
            for c in range(6):
                val = mat[r, c]
                txt_color = "white" if val >= 55.0 else "black"
                weight = "bold" if (r == c or (r, c) in highlight_cells) else "normal"
                ax.text(c, r, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=8.8, fontweight=weight)

        for (r, c) in highlight_cells:
            rect = mpatches.Rectangle(
                (c - 0.48, r - 0.48),
                0.96,
                0.96,
                fill=False,
                edgecolor="#e74c3c",
                linewidth=1.8,
                linestyle="--",
            )
            ax.add_patch(rect)

    cbar_ax = fig.add_axes([0.925, 0.17, 0.015, 0.67])
    cbar = fig.colorbar(im_last, cax=cbar_ax)
    cbar.set_label("Tỷ lệ phần trăm theo hàng (%)", fontsize=10.0, fontweight="bold")

    # Tính chênh lệch nhầm lẫn cho 2 cặp trọng tâm
    err_bld_imp_rgb = pct_rgb[1, 0] + pct_rgb[0, 1]
    err_bld_imp_ndsm = pct_ndsm[1, 0] + pct_ndsm[0, 1]
    err_tree_lv_rgb = pct_rgb[3, 2] + pct_rgb[2, 3]
    err_tree_lv_ndsm = pct_ndsm[3, 2] + pct_ndsm[2, 3]

    fig.suptitle(
        f"Ma trận nhầm lẫn chuẩn hóa (%) — {short}: Chỉ RGB vs RGB + nDSM\n"
        f"(Viền đỏ: Nhầm Building↔Imp: {err_bld_imp_rgb:.1f}% → {err_bld_imp_ndsm:.1f}% | "
        f"Nhầm Tree↔LowVeg: {err_tree_lv_rgb:.1f}% → {err_tree_lv_ndsm:.1f}%)",
        fontsize=12.8,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.075, right=0.905, top=0.83, bottom=0.16, wspace=0.22)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Biểu đồ 4 -> {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Vẽ 4 biểu đồ báo cáo (300 DPI) từ các file test_metrics_best_miou5.json."
    )
    parser.add_argument(
        "--exp_root",
        type=str,
        default="/home/work2/datct/experiments",
        help="Thư mục gốc chứa các thư mục thực nghiệm",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/home/work2/datct/experiments/report_charts_all4",
        help="Thư mục lưu 4 file biểu đồ PNG (300 DPI)",
    )
    parser.add_argument(
        "--cm_arch",
        type=str,
        choices=["convnextv2", "segformer", "unet"],
        default="convnextv2",
        help="Kiến trúc dùng để đối chiếu Ma trận nhầm lẫn RGB vs RGB+nDSM (mặc định: convnextv2)",
    )
    args = parser.parse_args()

    exp_root = Path(args.exp_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_all_metrics(exp_root)

    plot_fig1_grouped_inputs(metrics, out_dir / "fig1_grouped_inputs_comparison.png")
    plot_fig2_tradeoff(metrics, out_dir / "fig2_accuracy_vs_efficiency.png")
    plot_fig3_per_class_iou(metrics, out_dir / "fig3_per_class_iou_comparison.png")
    plot_fig4_confusion_matrices(metrics, args.cm_arch, out_dir / f"fig4_confusion_matrix_{args.cm_arch}_rgb_vs_ndsm.png")
    print(f"\n[DONE] Đã xuất đủ 4 biểu đồ 300 DPI tại: {out_dir}")


if __name__ == "__main__":
    main()
