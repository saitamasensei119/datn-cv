"""
Script tự động vẽ 5 bộ biểu đồ báo cáo chất lượng cao (300 DPI) cho toàn bộ 19 cấu hình
thực nghiệm FLAIR-HUB (12 lớp chuẩn IGN, 4 kiến trúc x 5 chế độ đầu vào):

  1. flair_fig1_grouped_inputs.png       : Cột nhóm 2x2 so sánh 4 kiến trúc x 5 đầu vào
                                           (Test mIoU-12, Height-4 mIoU, Building IoU, Building BIoU 2px).
  2. flair_fig2_per_class_iou_12cls.png  : IoU chi tiết cả 12 lớp chuẩn FLAIR (nhóm Height-4 / Ground-5 / Agri-3)
                                           trên 5 đầu vào (kiến trúc tham chiếu) & trên 4 kiến trúc (RGB + GT nDSM).
  3. flair_fig3_cross_domain_and_gap.png : Đối sánh Cross-Domain (Val vs Test D012-2019 vs Test D083-2020)
                                           và độ rộng Val–Test Gap trên 4 kiến trúc x 5 chế độ đầu vào.
  4. flair_fig4_confusion_matrix_12x12.png: Ma trận nhầm lẫn chuẩn hóa 12x12 (%) Chỉ RGB vs RGB+GT nDSM
                                           kèm Ma trận Hiệu ΔCM = CM(RGB+nDSM) - CM(RGB) trực quan hóa cặp sửa nhầm.
  5. flair_fig5_accuracy_vs_efficiency.png: Biểu đồ Pareto đánh đổi Độ chính xác (mIoU-12 & Height-4)
                                           vs Chi phí (Params M & Thời gian train 100 ep + VRAM).

Cách chạy trên Server:
    python3 scripts/generate_flair_report_charts.py \
      --exp_root /home/work2/datct/experiments \
      --out_dir /home/work2/datct/experiments/flair_report_charts_all19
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

# Bản đồ 19 thư mục thực nghiệm chuẩn trên Server (khớp 100% flair_experiments_list.txt)
FLAIR_MODEL_REGISTRY: Dict[str, Dict[str, Optional[str]]] = {
    "U-Net / Dual-UNet\n(ResNet-34)": {
        "rgb": "flair_unet_r34_rgb_ep100",
        "dsm": "flair_unet_r34_rgb_dsm_ep100",
        "gt_ndsm": "flair_unet_r34_rgb_ndsm_ep100",
        "gt_eval_pred": "flair_unet_r34_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_unet_r34_rgb_pred_ndsm_ep100",
    },
    "SegFormer\n(MiT-B2)": {
        "rgb": "flair_segformer_mit_b2_rgb_ep100",
        "dsm": "flair_segformer_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "flair_segformer_mit_b2_rgb_ndsm_ep100",
        "gt_eval_pred": "flair_segformer_mit_b2_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_segformer_mit_b2_rgb_pred_ndsm_ep100",
    },
    "ConvNeXt V2-Tiny\n(UPerNet LLRD)": {
        "rgb": "flair_convnextv2_tiny_rgb_llrd_ep100",
        "dsm": "flair_convnextv2_tiny_rgb_dsm_llrd_ep100",
        "gt_ndsm": "flair_convnextv2_tiny_rgb_ndsm_llrd_ep100",
        "gt_eval_pred": "flair_convnextv2_tiny_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_convnextv2_tiny_rgb_pred_ndsm_llrd_ep100",
    },
    "CMX\n(MiT-B2 Dual)": {
        "rgb": None,  # Dùng chung baseline RGB với SegFormer MiT-B2
        "dsm": "flair_cmx_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "flair_cmx_mit_b2_rgb_ndsm_ep100",
        "gt_eval_pred": "flair_cmx_mit_b2_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_cmx_mit_b2_rgb_pred_ndsm_ep100",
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
    "ConvNeXt V2-Tiny\n(UPerNet LLRD)": "#2ca02c",
    "CMX\n(MiT-B2 Dual)": "#d62728",
}

ARCH_SHORT: Dict[str, str] = {
    "U-Net / Dual-UNet\n(ResNet-34)": "U-Net R34",
    "SegFormer\n(MiT-B2)": "SegFormer B2",
    "ConvNeXt V2-Tiny\n(UPerNet LLRD)": "ConvNeXtV2-T",
    "CMX\n(MiT-B2 Dual)": "CMX MiT-B2",
}

ARCH_LOOKUP: Dict[str, str] = {
    "unet": "U-Net / Dual-UNet\n(ResNet-34)",
    "segformer": "SegFormer\n(MiT-B2)",
    "convnextv2": "ConvNeXt V2-Tiny\n(UPerNet LLRD)",
    "cmx": "CMX\n(MiT-B2 Dual)",
}

# 12 lớp chuẩn FLAIR-HUB theo ID gốc (0..11)
FLAIR_CLASS_LABELS_12: List[str] = [
    "Building",
    "Impervious",
    "Pervious",
    "Bare soil",
    "Water",
    "Herbaceous",
    "Agricultural",
    "Plowed",
    "Vineyard",
    "Deciduous",
    "Coniferous",
    "Brushwood",
]

# Sắp xếp trực quan theo 3 nhóm chức năng cho Biểu đồ 2 (Height-4 | Ground-5 | Agri-3)
ORDERED_CLASS_IDS: List[int] = [0, 9, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8]


def load_all_metrics(
    exp_root: Path,
    ckpt_name: str = "best_miou12",
    allow_missing: bool = False,
) -> Dict[str, Dict[str, Optional[dict]]]:
    loaded: Dict[str, Dict[str, Optional[dict]]] = {}
    missing: List[str] = []
    fname = f"test_metrics_{ckpt_name}.json"

    for arch_label, inp_map in FLAIR_MODEL_REGISTRY.items():
        loaded[arch_label] = {}
        for inp_key, folder_name in inp_map.items():
            if folder_name is None:
                loaded[arch_label][inp_key] = None
                continue
            f = exp_root / folder_name / fname
            if not f.is_file():
                missing.append(str(f))
                loaded[arch_label][inp_key] = None
                continue
            loaded[arch_label][inp_key] = json.loads(f.read_text(encoding="utf-8"))

    if missing and not allow_missing:
        print(f"[ERROR] Thiếu {len(missing)} file {fname}:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        sys.exit(1)

    return loaded


def get_metric(data: dict, key: str) -> float:
    pc = {int(c["class_id"]): c for c in data.get("per_class", [])}
    if key == "miou12":
        return float(data["mIoU_12_classes"])
    if key == "mbiou12":
        return float(data["mBIoU_12_classes"])
    if key == "height4":
        return float(data["mIoU_height_classes"])
    if key == "ground5":
        return float(data["mIoU_ground_classes"])
    if key == "bld_iou":
        return float(data.get("building_iou", pc[0]["iou"]))
    if key == "bld_biou":
        return float(data.get("building_biou", pc[0]["biou"]))
    if key.startswith("cls_"):
        cid = int(key.split("_")[1])
        return float(pc[cid]["iou"])
    raise KeyError(key)


def _auto_ylim(values: List[float], pad_bottom_ratio: float = 0.28, pad_top_ratio: float = 0.22, floor: float = 0.0, ceil: float = 100.0) -> Tuple[float, float]:
    if not values:
        return floor, ceil
    vmin = min(values)
    vmax = max(values)
    span = max(vmax - vmin, 3.0)
    lo = max(floor, vmin - span * pad_bottom_ratio)
    hi = min(ceil, vmax + span * pad_top_ratio)
    return lo, hi


# ---------------------------------------------------------------------------
# BIỂU ĐỒ 1: CỘT NHÓM 2x2 SO SÁNH 4 KIẾN TRÚC x 5 CHẾ ĐỘ ĐẦU VÀO
# ---------------------------------------------------------------------------
def plot_fig1_grouped_inputs(metrics: Dict[str, Dict[str, Optional[dict]]], out_path: Path):
    arches = list(FLAIR_MODEL_REGISTRY.keys())
    panel_specs = [
        ("miou12", "(a) Test mIoU 12 lớp chuẩn FLAIR (%)"),
        ("height4", "(b) Nhóm nhạy độ cao Height-4 mIoU (%) — Bld/Dec/Con/Bru"),
        ("bld_iou", "(c) Building IoU (%)"),
        ("bld_biou", "(d) Building BIoU — dải biên 2px / 40cm (%)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(18.5, 10.6))
    axes_flat = axes.ravel()
    bar_w = 0.155

    for ax, (m_key, title) in zip(axes_flat, panel_specs):
        x_base = np.arange(len(arches))
        all_vals: List[float] = []
        bars_to_annotate: List[Tuple[float, float]] = []

        for a_idx, arch in enumerate(arches):
            present = [(k, lbl, col) for (k, lbl, col) in INPUT_SPECS if metrics[arch].get(k) is not None]
            n_bars = len(present)
            if n_bars == 0:
                continue
            offsets = (np.arange(n_bars) - (n_bars - 1) / 2.0) * (bar_w + 0.012)

            for offset, (inp_key, _, color) in zip(offsets, present):
                val = get_metric(metrics[arch][inp_key], m_key)
                all_vals.append(val)
                xpos = x_base[a_idx] + offset
                ax.bar(xpos, val, width=bar_w, color=color, edgecolor="black", linewidth=0.55, zorder=3)
                bars_to_annotate.append((xpos, val))

        lo, hi = _auto_ylim(all_vals, pad_bottom_ratio=0.35, pad_top_ratio=0.28, floor=0.0, ceil=100.0)
        for xpos, val in bars_to_annotate:
            ax.text(
                xpos,
                val + (hi - lo) * 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                rotation=90,
            )

        ax.set_title(title, fontsize=12.0, fontweight="bold", pad=10)
        ax.set_xticks(x_base)
        ax.set_xticklabels(arches, fontsize=9.8, fontweight="bold")
        ax.set_ylim(lo, hi)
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
        fontsize=10.5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.012),
    )
    fig.suptitle(
        "So sánh hiệu năng 4 kiến trúc × 5 cấu hình đầu vào trên tập Test Cross-Domain FLAIR-HUB (1.231 mảnh: D012 & D083)",
        fontsize=14.2,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.91, bottom=0.11, wspace=0.14, hspace=0.28)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Biểu đồ 1 -> {out_path}")


# ---------------------------------------------------------------------------
# BIỂU ĐỒ 2: IoU CHI TIẾT 12 LỚP CHUẨN FLAIR (PHÂN NHÓM HEIGHT-4 / GROUND-5 / AGRI-3)
# ---------------------------------------------------------------------------
def plot_fig2_per_class_12(
    metrics: Dict[str, Dict[str, Optional[dict]]],
    ref_arch_key: str,
    out_path: Path,
):
    arch_ref = ARCH_LOOKUP[ref_arch_key]
    ref_short = ARCH_SHORT[arch_ref]
    class_labels = [FLAIR_CLASS_LABELS_12[cid] for cid in ORDERED_CLASS_IDS]
    x = np.arange(len(ORDERED_CLASS_IDS))

    fig, axes = plt.subplots(2, 1, figsize=(18.5, 10.8))

    def _decorate_group_bands(ax, ymax: float):
        # Height-4: 0..3 | Ground-5: 4..8 | Agri-3: 9..11
        ax.axvspan(-0.5, 3.5, color="#e8f5e9", alpha=0.45, zorder=0)
        ax.axvspan(3.5, 8.5, color="#e3f2fd", alpha=0.45, zorder=0)
        ax.axvspan(8.5, 11.5, color="#fff8e1", alpha=0.55, zorder=0)
        ax.axvline(3.5, color="#666666", linestyle=":", linewidth=1.1, zorder=1)
        ax.axvline(8.5, color="#666666", linestyle=":", linewidth=1.1, zorder=1)
        ax.text(1.5, ymax * 0.965, "Nhóm Nhạy Độ Cao (Height-4)", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#1b5e20")
        ax.text(6.0, ymax * 0.965, "Nhóm Bề Mặt Nền (Ground-5)", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#0d47a1")
        ax.text(10.0, ymax * 0.965, "Nông nghiệp / Hiếm (Agri-3)", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#e65100")

    # Panel (a): 5 đầu vào trên kiến trúc tham chiếu
    ax = axes[0]
    present_inputs = [(k, lbl, col) for (k, lbl, col) in INPUT_SPECS if metrics[arch_ref].get(k) is not None]
    n_in = len(present_inputs)
    w = 0.155
    offsets = (np.arange(n_in) - (n_in - 1) / 2.0) * (w + 0.008)
    max_v = 0.0
    for off, (k, lbl, col) in zip(offsets, present_inputs):
        vals = [get_metric(metrics[arch_ref][k], f"cls_{cid}") for cid in ORDERED_CLASS_IDS]
        max_v = max(max_v, max(vals))
        pos = x + off
        ax.bar(pos, vals, width=w, color=col, edgecolor="black", linewidth=0.45, label=lbl, zorder=3)
        for px, v in zip(pos, vals):
            ax.text(px, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", rotation=90)

    ymax_a = min(105.0, max_v + 16.0)
    _decorate_group_bands(ax, ymax_a)
    ax.set_title(f"(a) Tác động của 5 cấu hình đầu vào theo từng lớp ({ref_short})", fontsize=12.0, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels, fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Test IoU (%)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-0.6, 11.6)
    ax.set_ylim(0.0, ymax_a)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.89), ncol=5, fontsize=8.8, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): 4 kiến trúc trên cùng đầu vào RGB + GT nDSM
    ax = axes[1]
    arches = [a for a in FLAIR_MODEL_REGISTRY if metrics[a].get("gt_ndsm") is not None]
    n_a = len(arches)
    w2 = 0.19
    offsets2 = (np.arange(n_a) - (n_a - 1) / 2.0) * (w2 + 0.01)
    max_v2 = 0.0
    for off, arch in zip(offsets2, arches):
        vals = [get_metric(metrics[arch]["gt_ndsm"], f"cls_{cid}") for cid in ORDERED_CLASS_IDS]
        max_v2 = max(max_v2, max(vals))
        pos = x + off
        ax.bar(pos, vals, width=w2, color=ARCH_COLORS[arch], edgecolor="black", linewidth=0.45, label=ARCH_SHORT[arch], zorder=3)
        for px, v in zip(pos, vals):
            ax.text(px, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", rotation=90)

    ymax_b = min(105.0, max_v2 + 16.0)
    _decorate_group_bands(ax, ymax_b)
    ax.set_title("(b) So sánh 4 kiến trúc theo từng lớp trên cùng đầu vào RGB + GT nDSM", fontsize=12.0, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels, fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Test IoU (%)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-0.6, 11.6)
    ax.set_ylim(0.0, ymax_b)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.89), ncol=4, fontsize=9.0, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "So sánh chi tiết IoU trên 12 lớp chuẩn FLAIR-HUB (Tập Test Cross-Domain: D012-2019 & D083-2020)",
        fontsize=14.2,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.91, bottom=0.06, hspace=0.25)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Biểu đồ 2 -> {out_path}")


# ---------------------------------------------------------------------------
# BIỂU ĐỒ 3: PHÂN TÍCH CROSS-DOMAIN (VAL vs D012 vs D083) & VAL-TEST GAP
# ---------------------------------------------------------------------------
def plot_fig3_cross_domain_and_gap(
    metrics: Dict[str, Dict[str, Optional[dict]]],
    ref_arch_key: str,
    out_path: Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(18.0, 6.4))

    # Panel (a): Val vs Test D012-2019 vs Test D083-2020 trên kiến trúc tham chiếu (hoặc 4 kiến trúc trên GT nDSM)
    ax = axes[0]
    arch_ref = ARCH_LOOKUP[ref_arch_key]
    ref_short = ARCH_SHORT[arch_ref]
    present = [(k, lbl, col) for (k, lbl, col) in INPUT_SPECS if metrics[arch_ref].get(k) is not None]

    x = np.arange(len(present))
    w = 0.24
    val_vals, d012_vals, d083_vals = [], [], []
    for k, _, _ in present:
        d = metrics[arch_ref][k]
        val_vals.append(float((d.get("val_reference") or {}).get("val_mIoU_12_classes", 0.0)))
        per_dom = d.get("per_domain_test") or {}
        d012_vals.append(float((per_dom.get("D012-2019") or {}).get("mIoU_12_classes", 0.0)))
        d083_vals.append(float((per_dom.get("D083-2020") or {}).get("mIoU_12_classes", 0.0)))

    dom_series = [
        ("Validation (In-Domain: 4 tỉnh)", val_vals, "#34495e", -w - 0.01),
        ("Test D012-2019 (501 mảnh)", d012_vals, "#2980b9", 0.0),
        ("Test D083-2020 (730 mảnh)", d083_vals, "#e67e22", w + 0.01),
    ]
    all_a = val_vals + d012_vals + d083_vals
    lo_a, hi_a = _auto_ylim(all_a, pad_bottom_ratio=0.35, pad_top_ratio=0.25, floor=0.0, ceil=100.0)

    for lbl, vals, col, off in dom_series:
        pos = x + off
        ax.bar(pos, vals, width=w, color=col, edgecolor="black", linewidth=0.5, label=lbl, zorder=3)
        for px, v in zip(pos, vals):
            ax.text(px, v + (hi_a - lo_a) * 0.018, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", rotation=90)

    ax.set_title(f"(a) Phân rã In-Domain (Val) vs 2 Tỉnh Test Mới ({ref_short})", fontsize=11.8, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8.8, fontweight="bold", rotation=12, ha="right")
    ax.set_ylabel("mIoU-12 (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(lo_a, hi_a)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.legend(loc="upper right", fontsize=8.6, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): So sánh Val–Test Gap trên toàn bộ 4 kiến trúc x 5 đầu vào (Gap nhỏ hơn = tổng quát hóa Cross-Domain tốt hơn)
    ax = axes[1]
    arches = list(FLAIR_MODEL_REGISTRY.keys())
    x2 = np.arange(len(arches))
    bw = 0.155
    all_gaps: List[float] = []
    gap_annots: List[Tuple[float, float]] = []

    for a_idx, arch in enumerate(arches):
        pres = [(k, lbl, col) for (k, lbl, col) in INPUT_SPECS if metrics[arch].get(k) is not None]
        offs = (np.arange(len(pres)) - (len(pres) - 1) / 2.0) * (bw + 0.01)
        for off, (k, _, col) in zip(offs, pres):
            gap = float((metrics[arch][k].get("val_reference") or {}).get("val_test_miou12_gap", 0.0))
            all_gaps.append(gap)
            xpos = x2[a_idx] + off
            ax.bar(xpos, gap, width=bw, color=col, edgecolor="black", linewidth=0.5, zorder=3)
            gap_annots.append((xpos, gap))

    if all_gaps:
        lo_b, hi_b = _auto_ylim(
            all_gaps,
            pad_bottom_ratio=0.25,
            pad_top_ratio=0.30,
            floor=min(0.0, min(all_gaps) - 1.0),
            ceil=max(all_gaps) + 5.0,
        )
    else:
        lo_b, hi_b = 0.0, 15.0
    for xpos, gap in gap_annots:
        va = "bottom" if gap >= 0 else "top"
        dy = (hi_b - lo_b) * (0.018 if gap >= 0 else -0.018)
        ax.text(xpos, gap + dy, f"{gap:+.1f}", ha="center", va=va, fontsize=7.6, fontweight="bold", rotation=90)

    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("(b) Độ tụt Cross-Domain: Val–Test Gap (Val − Test mIoU-12, thấp hơn là bền hơn)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xticks(x2)
    ax.set_xticklabels(arches, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Val − Test mIoU-12 (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(lo_b, hi_b)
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
        fontsize=9.8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "Phân tích khả năng tổng quát hóa Cross-Domain trên 2 tỉnh hoàn toàn mới (FLAIR-HUB: D012-2019 & D083-2020)",
        fontsize=13.8,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.19, wspace=0.15)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Biểu đồ 3 -> {out_path}")


# ---------------------------------------------------------------------------
# BIỂU ĐỒ 4: MA TRẬN NHẦM LẪN 12x12 (%) — CHỈ RGB vs RGB+nDSM + MA TRẬN HIỆU ΔCM
# ---------------------------------------------------------------------------
def plot_fig4_confusion_matrices(
    metrics: Dict[str, Dict[str, Optional[dict]]],
    cm_arch_key: str,
    out_path: Path,
):
    arch_label = ARCH_LOOKUP[cm_arch_key]
    short = ARCH_SHORT[arch_label]

    d_rgb = metrics[arch_label].get("rgb")
    if d_rgb is None and cm_arch_key == "cmx":
        d_rgb = metrics[ARCH_LOOKUP["segformer"]].get("rgb")
    d_ndsm = metrics[arch_label].get("gt_ndsm")
    if d_rgb is None or d_ndsm is None:
        print(f"[SKIP] Biểu đồ 4: thiếu dữ liệu RGB hoặc GT nDSM cho {short}.")
        return

    cm_rgb = np.array(d_rgb["confusion_matrix"], dtype=np.float64)
    cm_ndsm = np.array(d_ndsm["confusion_matrix"], dtype=np.float64)

    # Sắp xếp hàng/cột theo nhóm Height-4 | Ground-5 | Agri-3 để khối nhầm lẫn lộ rõ
    idx = np.array(ORDERED_CLASS_IDS, dtype=np.int64)
    cm_rgb = cm_rgb[np.ix_(idx, idx)]
    cm_ndsm = cm_ndsm[np.ix_(idx, idx)]
    labels = [FLAIR_CLASS_LABELS_12[i] for i in ORDERED_CLASS_IDS]

    pct_rgb = cm_rgb / np.maximum(cm_rgb.sum(axis=1, keepdims=True), 1.0) * 100.0
    pct_ndsm = cm_ndsm / np.maximum(cm_ndsm.sum(axis=1, keepdims=True), 1.0) * 100.0
    diff_mat = pct_ndsm - pct_rgb

    fig, axes = plt.subplots(1, 3, figsize=(22.5, 7.2))

    # Panel 1 & 2: Confusion matrices chuẩn hóa
    for ax, mat, title in [
        (axes[0], pct_rgb, f"{short} — Chỉ RGB (mIoU-12 = {get_metric(d_rgb, 'miou12'):.2f}%)"),
        (axes[1], pct_ndsm, f"{short} — RGB + GT nDSM (mIoU-12 = {get_metric(d_ndsm, 'miou12'):.2f}%)"),
    ]:
        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(np.arange(12))
        ax.set_yticks(np.arange(12))
        ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=8.3, fontweight="bold")
        ax.set_yticklabels(labels, fontsize=8.3, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=9.8, fontweight="bold")
        ax.set_ylabel("Ground Truth", fontsize=9.8, fontweight="bold")

        # Đường ngăn 3 nhóm lớp (sau chỉ số 3 và 8)
        for sep in (3.5, 8.5):
            ax.axhline(sep, color="#444444", linestyle="--", linewidth=0.9)
            ax.axvline(sep, color="#444444", linestyle="--", linewidth=0.9)

        for r in range(12):
            for c in range(12):
                v = mat[r, c]
                if v < 0.5 and r != c:
                    continue
                txt_col = "white" if v >= 52.0 else "black"
                ax.text(c, r, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", color=txt_col, fontsize=7.0, fontweight="bold" if r == c else "normal")

    # Panel 3: Ma trận hiệu ΔCM = CM(RGB+nDSM) - CM(RGB)
    ax = axes[2]
    vmax_diff = max(10.0, min(25.0, float(np.max(np.abs(diff_mat)))))
    im_diff = ax.imshow(diff_mat, cmap="RdBu_r", vmin=-vmax_diff, vmax=vmax_diff)
    ax.set_title(f"Ma trận hiệu Δ = (RGB+nDSM) − (RGB) (%)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xticks(np.arange(12))
    ax.set_yticks(np.arange(12))
    ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=8.3, fontweight="bold")
    ax.set_yticklabels(labels, fontsize=8.3, fontweight="bold")
    ax.set_xlabel("Predicted (Đường chéo đỏ = tăng Recall; Ngoài chéo xanh = giảm nhầm)", fontsize=8.5, fontweight="bold")

    for sep in (3.5, 8.5):
        ax.axhline(sep, color="#444444", linestyle="--", linewidth=0.9)
        ax.axvline(sep, color="#444444", linestyle="--", linewidth=0.9)

    for r in range(12):
        for c in range(12):
            dv = diff_mat[r, c]
            if abs(dv) < 0.8 and r != c:
                continue
            txt_col = "white" if abs(dv) >= vmax_diff * 0.6 else "black"
            ax.text(c, r, f"{dv:+.1f}", ha="center", va="center", color=txt_col, fontsize=6.7, fontweight="bold" if r == c else "normal")

    cbar_ax = fig.add_axes([0.942, 0.19, 0.012, 0.65])
    cbar = fig.colorbar(im_diff, cax=cbar_ax)
    cbar.set_label("Δ tỷ lệ theo hàng (%)", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        f"Ma trận nhầm lẫn chuẩn hóa 12×12 (%) — {short} (Sắp nhóm: Height-4 | Ground-5 | Agri-3)",
        fontsize=14.0,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(left=0.055, right=0.928, top=0.86, bottom=0.19, wspace=0.22)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Biểu đồ 4 -> {out_path}")


# ---------------------------------------------------------------------------
# BIỂU ĐỒ 5: ĐÁNH ĐỔI ĐỘ CHÍNH XÁC VS CHI PHÍ TÍNH TOÁN (PARAMS & TRAIN TIME)
# ---------------------------------------------------------------------------
def plot_fig5_tradeoff(metrics: Dict[str, Dict[str, Optional[dict]]], out_path: Path):
    marker_map = {
        "rgb": ("o", "Chỉ RGB"),
        "dsm": ("s", "RGB + DSM"),
        "gt_ndsm": ("*", "RGB + GT nDSM"),
        "pred_ndsm": ("D", "Train Pred → Test Pred"),
    }
    size_map = {"rgb": 95, "dsm": 95, "gt_ndsm": 220, "pred_ndsm": 85}
    plot_keys = ["rgb", "dsm", "gt_ndsm", "pred_ndsm"]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6))
    xs1, ys1, xs2, ys2 = [], [], [], []

    for arch, inp_map in metrics.items():
        col = ARCH_COLORS[arch]
        short = ARCH_SHORT[arch]

        chain_x1, chain_y1, chain_x2, chain_y2 = [], [], [], []
        for k in ["rgb", "dsm", "gt_ndsm"]:
            d = inp_map.get(k)
            if d is None:
                continue
            eff = d.get("efficiency") or {}
            p_m = float(eff.get("total_params_m", 0.0))
            t_h = float(eff.get("total_train_time_hours", 0.0))
            m12 = get_metric(d, "miou12")
            h4 = get_metric(d, "height4")
            chain_x1.append(p_m)
            chain_y1.append(m12)
            chain_x2.append(t_h)
            chain_y2.append(h4)
        if len(chain_x1) >= 2:
            axes[0].plot(chain_x1, chain_y1, color=col, linestyle=":", linewidth=1.3, alpha=0.65, zorder=2)
            axes[1].plot(chain_x2, chain_y2, color=col, linestyle=":", linewidth=1.3, alpha=0.65, zorder=2)

        for k in plot_keys:
            d = inp_map.get(k)
            if d is None:
                continue
            eff = d.get("efficiency") or {}
            params_m = float(eff.get("total_params_m", 0.0))
            train_h = float(eff.get("total_train_time_hours", 0.0))
            vram_gb = float(eff.get("train_peak_vram_allocated_mb", 0.0)) / 1024.0
            m12 = get_metric(d, "miou12")
            h4 = get_metric(d, "height4")
            mk, _ = marker_map[k]
            sz = size_map[k]

            xs1.append(params_m)
            ys1.append(m12)
            xs2.append(train_h)
            ys2.append(h4)

            axes[0].scatter(params_m, m12, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)
            axes[1].scatter(train_h, h4, c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.7, zorder=4)

            if k in ("rgb", "gt_ndsm"):
                dy = 11 if k == "gt_ndsm" else -16
                tag1 = f"{short}\n({'nDSM' if k == 'gt_ndsm' else 'RGB'}: {m12:.2f}%)"
                axes[0].annotate(
                    tag1,
                    (params_m, m12),
                    xytext=(0, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.0,
                    fontweight="bold" if k == "gt_ndsm" else "normal",
                    color=col,
                )
                tag2 = f"{short} ({vram_gb:.1f}GB)\n{'nDSM' if k == 'gt_ndsm' else 'RGB'}: {h4:.2f}%"
                axes[1].annotate(
                    tag2,
                    (train_h, h4),
                    xytext=(0, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.8,
                    fontweight="bold" if k == "gt_ndsm" else "normal",
                    color=col,
                )

    axes[0].set_title("(a) Quy mô tham số vs Test mIoU-12 (%)", fontsize=12.0, fontweight="bold", pad=10)
    axes[0].set_xlabel("Tổng số tham số (Triệu — Params M)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Test mIoU-12 FLAIR-HUB (%)", fontsize=10.5, fontweight="bold")
    if xs1:
        axes[0].set_xlim(min(xs1) - 6.0, max(xs1) + 8.0)
        axes[0].set_ylim(*_auto_ylim(ys1, pad_bottom_ratio=0.22, pad_top_ratio=0.24))
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].set_title("(b) Thời gian train (100 ep) vs Nhóm nhạy độ cao Height-4 (%)", fontsize=12.0, fontweight="bold", pad=10)
    axes[1].set_xlabel("Tổng thời gian huấn luyện 100 Epochs (Giờ GPU)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Test Height-4 mIoU (%)", fontsize=10.5, fontweight="bold")
    if xs2:
        span_x2 = max(max(xs2) - min(xs2), 0.5)
        axes[1].set_xlim(max(0.0, min(xs2) - span_x2 * 0.16), max(xs2) + span_x2 * 0.22)
        axes[1].set_ylim(*_auto_ylim(ys2, pad_bottom_ratio=0.22, pad_top_ratio=0.24))
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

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
        "Phân tích đánh đổi giữa Độ chính xác phân đoạn và Chi phí tính toán (100 Epochs — FLAIR-HUB)",
        fontsize=14.0,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.19, wspace=0.16)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Biểu đồ 5 -> {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Vẽ 5 biểu đồ báo cáo (300 DPI) cho toàn bộ 19 cấu hình thực nghiệm FLAIR-HUB."
    )
    parser.add_argument(
        "--exp_root",
        type=str,
        default="/home/work2/datct/experiments",
        help="Thư mục gốc chứa các thư mục experiments/flair_*",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Thư mục lưu 5 file biểu đồ PNG (mặc định: <exp_root>/flair_report_charts_all19)",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        choices=["best_miou12", "best_building_iou"],
        default="best_miou12",
        help="Checkpoint dùng để vẽ biểu đồ (mặc định: best_miou12)",
    )
    parser.add_argument(
        "--ref_arch",
        type=str,
        choices=["convnextv2", "segformer", "unet", "cmx"],
        default="convnextv2",
        help="Kiến trúc tham chiếu cho Panel (a) của Biểu đồ 2 & 3 (mặc định: convnextv2)",
    )
    parser.add_argument(
        "--cm_arch",
        type=str,
        choices=["convnextv2", "segformer", "unet", "cmx"],
        default="convnextv2",
        help="Kiến trúc dùng để đối chiếu Ma trận nhầm lẫn 12x12 RGB vs RGB+nDSM (mặc định: convnextv2)",
    )
    parser.add_argument(
        "--allow_missing",
        action="store_true",
        help="Vẫn vẽ biểu đồ nếu thiếu một vài thư mục thực nghiệm",
    )
    args = parser.parse_args()

    exp_root = Path(args.exp_root)
    out_dir = Path(args.out_dir) if args.out_dir else (exp_root / "flair_report_charts_all19")
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_all_metrics(exp_root, ckpt_name=args.ckpt, allow_missing=args.allow_missing)

    plot_fig1_grouped_inputs(metrics, out_dir / "flair_fig1_grouped_inputs.png")
    plot_fig2_per_class_12(metrics, args.ref_arch, out_dir / f"flair_fig2_per_class_iou_12cls_{args.ref_arch}.png")
    plot_fig3_cross_domain_and_gap(metrics, args.ref_arch, out_dir / f"flair_fig3_cross_domain_and_gap_{args.ref_arch}.png")
    plot_fig4_confusion_matrices(metrics, args.cm_arch, out_dir / f"flair_fig4_confusion_matrix_12x12_{args.cm_arch}.png")
    plot_fig5_tradeoff(metrics, out_dir / "flair_fig5_accuracy_vs_efficiency.png")

    print(f"\n[DONE] Đã xuất đủ 5 biểu đồ FLAIR-HUB (300 DPI) tại: {out_dir}")


if __name__ == "__main__":
    main()
