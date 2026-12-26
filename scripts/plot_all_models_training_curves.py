"""
Script tổng hợp và vẽ trọn bộ biểu đồ đường cong huấn luyện (300 DPI) cho toàn bộ 4 kiến trúc
(U-Net R34, SegFormer MiT-B2, ConvNeXt V2-Tiny, CMX MiT-B2) × 4 chế độ đầu vào được huấn luyện
(Chỉ RGB, RGB+DSM, RGB+GT nDSM, RGB+Pred nDSM) trên cả ISPRS Potsdam và FLAIR-HUB (30 runs).

Bộ hình đầu ra thiết kế chống rối ("anti-spaghetti"), chuẩn cho cả Slide 16:9 và Quyển ĐATN A4:
  Với mỗi bộ dữ liệu (`potsdam` và `flair`):
    1. <ds>_curves_4archs_compact_<inp>.png  : 1×2 gọn cho Slide (Train/Val Loss + Val mIoU chính & ★ Best Ep)
    2. <ds>_curves_4archs_4panels_<inp>.png  : 2×2 cho Quyển báo cáo (Loss, Val mIoU, Val Building IoU, Val Building BIoU)
    3. <ds>_curves_4inputs_<ref_arch>.png    : 1×3 so sánh tác động 4 đầu vào trên 1 kiến trúc tham chiếu
                                               (Val Loss | Val mIoU chính | Val Building IoU)
    4. <ds>_curves_all15_appendix_grid.png   : Lưới 2×2 (4 ô = 4 kiến trúc, mỗi ô 3–4 đường đầu vào) thay thế 15 ảnh lẻ ở Phụ lục

  Hình đối sánh song hành (khi chạy `--dataset both`):
    5. both_datasets_4archs_side_by_side_<inp>.png : 1×2 đặt cạnh nhau Potsdam (In-Domain) vs FLAIR-HUB (Cross-Domain)

  Bảng thống kê hội tụ:
    - convergence_summary.md & convergence_summary.json (Best Ep, Train/Val Loss Gap, Val mIoU/Bld IoU/BIoU, Thời gian)

Cách chạy trên Server:
    python3 scripts/plot_all_models_training_curves.py \
      --exp_root /home/work2/datct/experiments \
      --dataset both \
      --compare_input gt_ndsm \
      --ref_arch convnextv2 \
      --out_dir /home/work2/datct/experiments/training_curves_report
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


ARCH_ORDER = ["unet", "segformer", "convnextv2", "cmx"]
ARCH_META: Dict[str, Tuple[str, str]] = {
    "unet": ("U-Net / Dual-UNet (R34)", "#1f77b4"),
    "segformer": ("SegFormer (MiT-B2)", "#ff7f0e"),
    "convnextv2": ("ConvNeXt V2-Tiny", "#2ca02c"),
    "cmx": ("CMX (MiT-B2 Dual)", "#d62728"),
}

INPUT_ORDER = ["rgb", "dsm", "gt_ndsm", "pred_ndsm"]
INPUT_META: Dict[str, Tuple[str, str]] = {
    "rgb": ("Chỉ RGB", "#7f8c8d"),
    "dsm": ("RGB + DSM", "#3498db"),
    "gt_ndsm": ("RGB + GT nDSM", "#27ae60"),
    "pred_ndsm": ("RGB + Pred nDSM", "#9b59b6"),
}

POTSDAM_REGISTRY: Dict[str, Dict[str, Optional[str]]] = {
    "unet": {
        "rgb": "unet_r34_rgb_baseline",
        "dsm": "unet_r34_rgb_dsm_ep100",
        "gt_ndsm": "unet_r34_rgb_ndsm_ep100",
        "pred_ndsm": "unet_r34_rgb_pred_ndsm_ep100",
    },
    "segformer": {
        "rgb": "segformer_mit_b2_rgb_ep100",
        "dsm": "segformer_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "segformer_mit_b2_rgb_ndsm_ep100",
        "pred_ndsm": "segformer_mit_b2_rgb_pred_ndsm_ep100",
    },
    "convnextv2": {
        "rgb": "convnextv2_tiny_upernet_rgb_ep100",
        "dsm": "convnextv2_tiny_upernet_rgb_dsm_ep100",
        "gt_ndsm": "convnextv2_tiny_upernet_rgb_ndsm_ep100",
        "pred_ndsm": "convnextv2_tiny_upernet_rgb_pred_ndsm_ep100",
    },
    "cmx": {
        "rgb": None,  # CMX song nhánh không có bản 1 nhánh chỉ RGB
        "dsm": "cmx_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "cmx_mit_b2_rgb_ndsm_ep100",
        "pred_ndsm": "cmx_mit_b2_rgb_pred_ndsm_ep100",
    },
}

FLAIR_REGISTRY: Dict[str, Dict[str, Optional[str]]] = {
    "unet": {
        "rgb": "flair_unet_r34_rgb_ep100",
        "dsm": "flair_unet_r34_rgb_dsm_ep100",
        "gt_ndsm": "flair_unet_r34_rgb_ndsm_ep100",
        "pred_ndsm": "flair_unet_r34_rgb_pred_ndsm_ep100",
    },
    "segformer": {
        "rgb": "flair_segformer_mit_b2_rgb_ep100",
        "dsm": "flair_segformer_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "flair_segformer_mit_b2_rgb_ndsm_ep100",
        "pred_ndsm": "flair_segformer_mit_b2_rgb_pred_ndsm_ep100",
    },
    "convnextv2": {
        "rgb": "flair_convnextv2_tiny_rgb_llrd_ep100",
        "dsm": "flair_convnextv2_tiny_rgb_dsm_llrd_ep100",
        "gt_ndsm": "flair_convnextv2_tiny_rgb_ndsm_llrd_ep100",
        "pred_ndsm": "flair_convnextv2_tiny_rgb_pred_ndsm_llrd_ep100",
    },
    "cmx": {
        "rgb": None,
        "dsm": "flair_cmx_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "flair_cmx_mit_b2_rgb_ndsm_ep100",
        "pred_ndsm": "flair_cmx_mit_b2_rgb_pred_ndsm_ep100",
    },
}

DATASET_SPECS = {
    "potsdam": {
        "registry": POTSDAM_REGISTRY,
        "display_name": "ISPRS Potsdam (In-Domain, 5 cm/px)",
        "short_name": "Potsdam",
        "primary_val_key": "val_mIoU_5cls",
        "primary_val_label": "Val mIoU 5-cls ISPRS (%)",
        "biou_label": "Val Building BIoU — 5px (%)",
        "test_json_name": "test_metrics_best_miou5.json",
        "test_miou_key": "mIoU_5_foreground_classes",
    },
    "flair": {
        "registry": FLAIR_REGISTRY,
        "display_name": "FLAIR-HUB (Cross-Domain, 20 cm/px)",
        "short_name": "FLAIR-HUB",
        "primary_val_key": "val_mIoU_12",
        "primary_val_label": "Val mIoU-12 IGN (%)",
        "biou_label": "Val Building BIoU — 2px (%)",
        "test_json_name": "test_metrics_best_miou12.json",
        "test_miou_key": "mIoU_12_classes",
    },
}


def _load_json(path: Path) -> Optional[dict]:
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _lazy_torch_load(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        import torch  # noqa: WPS433

        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[WARN] Không thể đọc {path}: {exc}")
        return None


def _ema_smooth(values: List[float], alpha: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if alpha <= 0.0 or len(arr) <= 2:
        return arr
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * out[i - 1] + (1.0 - alpha) * arr[i]
    return out


def _find_test_json(exp_dir: Path, preferred_name: str) -> Optional[dict]:
    obj = _load_json(exp_dir / preferred_name)
    if obj is not None:
        return obj
    for p in sorted(exp_dir.glob("test_metrics_*.json")):
        if "best_building_iou" not in p.name:
            obj = _load_json(p)
            if obj is not None:
                return obj
    return None


def load_run_record(exp_dir: Path, ds_key: str) -> Optional[dict]:
    """Đọc lịch sử huấn luyện & siêu dữ liệu hội tụ cho 1 run (ưu tiên JSON, fallback lazy torch)."""
    if not exp_dir.exists():
        return None

    spec = DATASET_SPECS[ds_key]
    p_key = spec["primary_val_key"]

    h_obj = _load_json(exp_dir / "training_history.json")
    hist = h_obj.get("history") if isinstance(h_obj, dict) else None
    total_min = h_obj.get("total_train_time_min") if isinstance(h_obj, dict) else None

    if hist is None:
        ckpt = _lazy_torch_load(exp_dir / "checkpoints" / "last_checkpoint.pt")
        if ckpt and ckpt.get("history"):
            hist = ckpt["history"]
            if ckpt.get("total_train_time_sec") is not None:
                total_min = round(float(ckpt["total_train_time_sec"]) / 60.0, 2)

    if not hist or not hist.get("train_loss"):
        return None

    tm = _find_test_json(exp_dir, spec["test_json_name"])
    primary_series = hist.get(p_key) or hist.get("val_mIoU_6cls") or []

    # Best Epoch khớp 100% với test_metrics_best_miou*.json
    best_ep: Optional[int] = None
    if tm and isinstance(tm.get("best_epoch"), (int, float)) and int(tm["best_epoch"]) >= 1:
        best_ep = int(tm["best_epoch"])
    elif primary_series:
        best_ep = int(np.argmax(primary_series)) + 1

    if total_min is None:
        eff = (tm or {}).get("efficiency") or {}
        if "total_train_time_min" in eff:
            total_min = float(eff["total_train_time_min"])
        elif hist.get("epoch_time_sec"):
            total_min = round(float(sum(hist["epoch_time_sec"])) / 60.0, 2)

    time_to_best_min: Optional[float] = None
    if best_ep is not None and hist.get("epoch_time_sec") and len(hist["epoch_time_sec"]) >= best_ep:
        time_to_best_min = round(float(sum(hist["epoch_time_sec"][:best_ep])) / 60.0, 2)
    elif tm and (tm.get("efficiency") or {}).get("time_to_best_epoch_sec") is not None:
        time_to_best_min = round(float(tm["efficiency"]["time_to_best_epoch_sec"]) / 60.0, 2)

    n_epochs = len(hist["train_loss"])
    bi = (best_ep - 1) if (best_ep is not None and 1 <= best_ep <= n_epochs) else (n_epochs - 1)

    def _at(key: str, idx: int) -> Optional[float]:
        arr = hist.get(key)
        if arr and 0 <= idx < len(arr):
            return float(arr[idx])
        return None

    return {
        "dir": str(exp_dir),
        "n_epochs": n_epochs,
        "best_epoch": best_ep,
        "total_train_time_min": total_min,
        "time_to_best_min": time_to_best_min,
        "final_train_loss": _at("train_loss", n_epochs - 1),
        "final_val_loss": _at("val_loss", n_epochs - 1),
        "best_val_loss": _at("val_loss", bi),
        "val_primary_at_best": _at(p_key, bi),
        "val_bld_iou_at_best": _at("val_building_iou", bi),
        "val_bld_biou_at_best": _at("val_building_biou", bi),
        "test_primary": float(tm[spec["test_miou_key"]]) if (tm and spec["test_miou_key"] in tm) else None,
        "history": hist,
    }


def load_dataset_histories(exp_root: Path, ds_key: str) -> Dict[str, Dict[str, Optional[dict]]]:
    reg = DATASET_SPECS[ds_key]["registry"]
    loaded: Dict[str, Dict[str, Optional[dict]]] = {}
    missing: List[str] = []

    for arch in ARCH_ORDER:
        loaded[arch] = {}
        for inp in INPUT_ORDER:
            folder = reg[arch][inp]
            if folder is None:
                loaded[arch][inp] = None
                continue
            rec = load_run_record(exp_root / folder, ds_key)
            loaded[arch][inp] = rec
            if rec is None:
                missing.append(f"{ds_key}/{arch}/{inp} ({exp_root / folder})")

    if missing:
        print(f"[WARN] Thiếu training_history.json cho {len(missing)} cấu hình ({ds_key}):")
        for m in missing:
            print(f"  - {m}")
    return loaded


def _import_plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError as exc:
        raise ImportError(
            "Thiếu `matplotlib` để vẽ biểu đồ. Chạy trên Server Linux hoặc thêm `--no_plots`."
        ) from exc


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.30)


def _plot_curve(ax, values: List[float], color: str, label: Optional[str], linestyle: str = "-", lw: float = 2.0, smooth: float = 0.0, alpha: float = 1.0):
    ep = np.arange(1, len(values) + 1)
    if smooth > 0.0:
        ax.plot(ep, values, color=color, linestyle=linestyle, linewidth=0.9, alpha=0.22)
        y = _ema_smooth(values, smooth)
        ax.plot(ep, y, color=color, linestyle=linestyle, linewidth=lw, alpha=alpha, label=label)
    else:
        ax.plot(ep, values, color=color, linestyle=linestyle, linewidth=lw, alpha=alpha, label=label)


def plot_4archs_compact(
    ds_data: Dict[str, Dict[str, Optional[dict]]],
    ds_key: str,
    inp_key: str,
    out_path: Path,
    smooth: float = 0.0,
) -> bool:
    """Hình 1A (1x2 gọn cho Slide, 300 DPI): 4 kiến trúc trên cùng 1 đầu vào (Loss + Val mIoU chính & ★)."""
    spec = DATASET_SPECS[ds_key]
    p_key = spec["primary_val_key"]
    inp_label = INPUT_META[inp_key][0]

    active = [(a, ds_data[a][inp_key]) for a in ARCH_ORDER if ds_data[a].get(inp_key) is not None]
    if not active:
        return False

    plt = _import_plt()
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.7))
    ax0, ax1 = axes[0], axes[1]

    for arch, rec in active:
        a_label, color = ARCH_META[arch]
        hist = rec["history"]
        _plot_curve(ax0, hist["train_loss"], color, f"{a_label} (Train)", linestyle="-", lw=2.0, smooth=smooth)
        if hist.get("val_loss"):
            _plot_curve(ax0, hist["val_loss"], color, f"{a_label} (Val)", linestyle="--", lw=1.7, smooth=smooth, alpha=0.85)

        series = hist.get(p_key) or []
        if series:
            _plot_curve(ax1, series, color, a_label, linestyle="-", lw=2.2, smooth=smooth)
            be = rec["best_epoch"]
            if be is not None and 1 <= be <= len(series):
                bv = series[be - 1]
                ax1.scatter(
                    [be],
                    [bv],
                    color=color,
                    marker="*",
                    s=220,
                    zorder=6,
                    edgecolors="black",
                    linewidths=0.75,
                    label=f"★ {a_label}: Ep {be} ({bv:.2f}%)",
                )

    ax0.set_title("(a) Hàm mất mát Train (nét liền) & Val (nét đứt)", fontsize=11.5, fontweight="bold", pad=8)
    ax0.set_xlabel("Epoch", fontsize=10.5)
    ax0.set_ylabel("Loss (0.5 CE + 0.5 Soft Dice)", fontsize=10.5)
    _style_axis(ax0)
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.3, frameon=True)

    ax1.set_title(f"(b) {spec['primary_val_label']} & Best Checkpoint", fontsize=11.5, fontweight="bold", pad=8)
    ax1.set_xlabel("Epoch", fontsize=10.5)
    ax1.set_ylabel(spec["primary_val_label"], fontsize=10.5)
    _style_axis(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.3, frameon=True)

    fig.suptitle(
        f"So sánh hội tụ 4 kiến trúc trên đầu vào {inp_label} — {spec['display_name']}",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_4archs_4panels(
    ds_data: Dict[str, Dict[str, Optional[dict]]],
    ds_key: str,
    inp_key: str,
    out_path: Path,
    smooth: float = 0.0,
) -> bool:
    """Hình 1B (2x2 chi tiết cho Quyển ĐATN, 300 DPI): Loss, Val mIoU, Val Building IoU, Val Building BIoU."""
    spec = DATASET_SPECS[ds_key]
    p_key = spec["primary_val_key"]
    inp_label = INPUT_META[inp_key][0]

    active = [(a, ds_data[a][inp_key]) for a in ARCH_ORDER if ds_data[a].get(inp_key) is not None]
    if not active:
        return False

    plt = _import_plt()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))

    # [0,0] Loss
    ax = axes[0, 0]
    for arch, rec in active:
        a_label, color = ARCH_META[arch]
        hist = rec["history"]
        _plot_curve(ax, hist["train_loss"], color, f"{a_label} (Train)", linestyle="-", lw=2.0, smooth=smooth)
        if hist.get("val_loss"):
            _plot_curve(ax, hist["val_loss"], color, f"{a_label} (Val)", linestyle="--", lw=1.6, smooth=smooth, alpha=0.82)
    ax.set_title("(a) Hàm mất mát Train (nét liền) & Val (nét đứt)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    _style_axis(ax)
    ax.legend(fontsize=8.0, ncol=2, loc="upper right", frameon=True)

    # [0,1] Primary Val mIoU
    ax = axes[0, 1]
    for arch, rec in active:
        a_label, color = ARCH_META[arch]
        series = rec["history"].get(p_key) or []
        if not series:
            continue
        be = rec["best_epoch"]
        lbl = f"{a_label} (★ Ep {be}: {series[be - 1]:.2f}%)" if (be and 1 <= be <= len(series)) else a_label
        _plot_curve(ax, series, color, lbl, linestyle="-", lw=2.2, smooth=smooth)
        if be and 1 <= be <= len(series):
            ax.scatter([be], [series[be - 1]], color=color, marker="*", s=200, zorder=6, edgecolors="black", linewidths=0.75)
    ax.set_title(f"(b) {spec['primary_val_label']}", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(spec["primary_val_label"])
    _style_axis(ax)
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)

    # [1,0] Val Building IoU
    ax = axes[1, 0]
    has_bld = sum(1 for _, r in active if r["history"].get("val_building_iou")) >= 2
    k10 = "val_building_iou" if has_bld else ("val_mF1_6cls" if ds_key == "potsdam" else "val_mIoU_height")
    t10 = "(c) Validation Building IoU (%)" if has_bld else "(c) Validation Metric phụ (%)"
    for arch, rec in active:
        a_label, color = ARCH_META[arch]
        series = rec["history"].get(k10) or []
        if not series:
            continue
        _plot_curve(ax, series, color, a_label, linestyle="-", lw=2.1, smooth=smooth)
        be = rec["best_epoch"]
        if be and 1 <= be <= len(series):
            ax.scatter([be], [series[be - 1]], color=color, marker="*", s=160, zorder=6, edgecolors="black", linewidths=0.7)
    ax.set_title(t10, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("IoU (%)")
    _style_axis(ax)
    ax.legend(fontsize=8.8, loc="lower right", frameon=True)

    # [1,1] Val Building BIoU
    ax = axes[1, 1]
    has_biou = sum(1 for _, r in active if r["history"].get("val_building_biou")) >= 2
    k11 = "val_building_biou" if has_biou else "val_OA"
    t11 = f"(d) {spec['biou_label']}" if has_biou else "(d) Validation Overall Accuracy (%)"
    y11 = "Building BIoU (%)" if has_biou else "Overall Accuracy (%)"
    for arch, rec in active:
        a_label, color = ARCH_META[arch]
        series = rec["history"].get(k11) or []
        if not series:
            continue
        _plot_curve(ax, series, color, a_label, linestyle="-", lw=2.1, smooth=smooth)
        be = rec["best_epoch"]
        if be and 1 <= be <= len(series):
            ax.scatter([be], [series[be - 1]], color=color, marker="*", s=160, zorder=6, edgecolors="black", linewidths=0.7)
    ax.set_title(t11, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(y11)
    _style_axis(ax)
    ax.legend(fontsize=8.8, loc="lower right", frameon=True)

    fig.suptitle(
        f"Phân tích chi tiết quá trình hội tụ 4 kiến trúc ({inp_label}) — {spec['display_name']}",
        fontsize=13.4,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_4inputs_on_ref_arch(
    ds_data: Dict[str, Dict[str, Optional[dict]]],
    ds_key: str,
    ref_arch: str,
    out_path: Path,
    smooth: float = 0.0,
) -> bool:
    """Hình 2 (1x3 ngang, 300 DPI): Tác động của 4 chế độ đầu vào trên 1 kiến trúc tham chiếu."""
    spec = DATASET_SPECS[ds_key]
    p_key = spec["primary_val_key"]
    a_label = ARCH_META[ref_arch][0]

    active = [(inp, ds_data[ref_arch][inp]) for inp in INPUT_ORDER if ds_data[ref_arch].get(inp) is not None]
    if not active:
        return False

    plt = _import_plt()
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4))

    # [0] Val Loss
    ax = axes[0]
    for inp, rec in active:
        i_label, color = INPUT_META[inp]
        vloss = rec["history"].get("val_loss") or []
        if vloss:
            _plot_curve(ax, vloss, color, i_label, linestyle="-", lw=2.1, smooth=smooth)
    ax.set_title("(a) Validation Loss theo Epoch", fontsize=11.2, fontweight="bold", pad=8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val Loss")
    _style_axis(ax)

    # [1] Primary Val mIoU
    ax = axes[1]
    for inp, rec in active:
        i_label, color = INPUT_META[inp]
        series = rec["history"].get(p_key) or []
        if not series:
            continue
        be = rec["best_epoch"]
        lbl = f"{i_label} (★ Ep {be}: {series[be - 1]:.2f}%)" if (be and 1 <= be <= len(series)) else i_label
        _plot_curve(ax, series, color, lbl, linestyle="-", lw=2.2, smooth=smooth)
        if be and 1 <= be <= len(series):
            ax.scatter([be], [series[be - 1]], color=color, marker="*", s=200, zorder=6, edgecolors="black", linewidths=0.75)
    ax.set_title(f"(b) {spec['primary_val_label']}", fontsize=11.2, fontweight="bold", pad=8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(spec["primary_val_label"])
    _style_axis(ax)

    # [2] Val Building IoU
    ax = axes[2]
    has_bld = sum(1 for _, r in active if r["history"].get("val_building_iou")) >= 2
    k2 = "val_building_iou" if has_bld else "val_OA"
    t2 = "(c) Validation Building IoU (%)" if has_bld else "(c) Validation OA (%)"
    for inp, rec in active:
        i_label, color = INPUT_META[inp]
        series = rec["history"].get(k2) or []
        if not series:
            continue
        _plot_curve(ax, series, color, i_label, linestyle="-", lw=2.1, smooth=smooth)
        be = rec["best_epoch"]
        if be and 1 <= be <= len(series):
            ax.scatter([be], [series[be - 1]], color=color, marker="*", s=160, zorder=6, edgecolors="black", linewidths=0.7)
    ax.set_title(t2, fontsize=11.2, fontweight="bold", pad=8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Building IoU (%)" if has_bld else "OA (%)")
    _style_axis(ax)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=9.2, frameon=True)
    fig.suptitle(
        f"Tác động của 4 chế độ đầu vào lên quá trình hội tụ ({a_label}) — {spec['display_name']}",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.11, 1, 0.93])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_all15_appendix_grid(
    ds_data: Dict[str, Dict[str, Optional[dict]]],
    ds_key: str,
    out_path: Path,
    smooth: float = 0.0,
) -> bool:
    """Hình 3 (Lưới 2x2 cho Phụ lục, 300 DPI): 4 ô = 4 kiến trúc, mỗi ô vẽ đầy đủ 3–4 đầu vào (Val mIoU chính)."""
    spec = DATASET_SPECS[ds_key]
    p_key = spec["primary_val_key"]

    any_rec = any(ds_data[a].get(i) is not None for a in ARCH_ORDER for i in INPUT_ORDER)
    if not any_rec:
        return False

    plt = _import_plt()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), sharex=True, sharey=True)

    # Dùng chung khoảng trục Y trên cả 4 ô để đối chiếu trực giác chính xác!
    all_vals: List[float] = []
    for a in ARCH_ORDER:
        for inp in INPUT_ORDER:
            rec = ds_data[a].get(inp)
            if rec and rec["history"].get(p_key):
                arr = rec["history"][p_key]
                # Bỏ qua 3 epoch đầu khởi động để không kéo trục Y xuống quá thấp
                tail = arr[3:] if len(arr) > 5 else arr
                all_vals.extend(tail)

    y_min = max(0.0, float(np.percentile(all_vals, 2)) - 2.5) if all_vals else 0.0
    y_max = min(100.0, float(np.max(all_vals)) + 2.0) if all_vals else 100.0

    legend_handles = {}
    for idx, arch in enumerate(ARCH_ORDER):
        ax = axes[idx // 2, idx % 2]
        a_label = ARCH_META[arch][0]
        for inp in INPUT_ORDER:
            rec = ds_data[arch].get(inp)
            if rec is None:
                continue
            i_label, color = INPUT_META[inp]
            series = rec["history"].get(p_key) or []
            if not series:
                continue
            be = rec["best_epoch"]
            be_txt = f"Ep {be}: {series[be - 1]:.2f}%" if (be and 1 <= be <= len(series)) else ""
            _plot_curve(ax, series, color, f"{i_label} ({be_txt})", linestyle="-", lw=2.0, smooth=smooth)
            if be and 1 <= be <= len(series):
                ax.scatter([be], [series[be - 1]], color=color, marker="*", s=165, zorder=6, edgecolors="black", linewidths=0.7)
            if inp not in legend_handles:
                legend_handles[inp] = (i_label, color)

        ax.set_title(f"({chr(97 + idx)}) {a_label}", fontsize=11.5, fontweight="bold")
        ax.set_ylim(y_min, y_max)
        if idx // 2 == 1:
            ax.set_xlabel("Epoch", fontsize=10.5)
        if idx % 2 == 0:
            ax.set_ylabel(spec["primary_val_label"], fontsize=10.5)
        _style_axis(ax)
        ax.legend(fontsize=8.2, loc="lower right", frameon=True)

    fig.suptitle(
        f"Toàn cảnh hội tụ 15 mô hình (4 kiến trúc × 4 đầu vào) — {spec['display_name']}",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_side_by_side_datasets(
    all_data: Dict[str, Dict[str, Dict[str, Optional[dict]]]],
    inp_key: str,
    out_path: Path,
    smooth: float = 0.0,
) -> bool:
    """Hình 4 (1x2 Slide tổng kết, 300 DPI): Đối sánh song hành Potsdam (In-Domain) vs FLAIR-HUB (Cross-Domain)."""
    if "potsdam" not in all_data or "flair" not in all_data:
        return False

    inp_label = INPUT_META[inp_key][0]
    plt = _import_plt()
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))

    for col_idx, ds_key in enumerate(("potsdam", "flair")):
        ax = axes[col_idx]
        spec = DATASET_SPECS[ds_key]
        p_key = spec["primary_val_key"]
        ds_data = all_data[ds_key]
        for arch in ARCH_ORDER:
            rec = ds_data[arch].get(inp_key)
            if rec is None:
                continue
            a_label, color = ARCH_META[arch]
            series = rec["history"].get(p_key) or []
            if not series:
                continue
            be = rec["best_epoch"]
            lbl = f"{a_label} (★ Ep {be}: {series[be - 1]:.2f}%)" if (be and 1 <= be <= len(series)) else a_label
            _plot_curve(ax, series, color, lbl, linestyle="-", lw=2.2, smooth=smooth)
            if be and 1 <= be <= len(series):
                ax.scatter([be], [series[be - 1]], color=color, marker="*", s=210, zorder=6, edgecolors="black", linewidths=0.75)

        ax.set_title(f"({chr(97 + col_idx)}) {spec['display_name']}", fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("Epoch", fontsize=10.5)
        ax.set_ylabel(spec["primary_val_label"], fontsize=10.5)
        _style_axis(ax)
        ax.legend(fontsize=8.4, loc="lower right", frameon=True)

    fig.suptitle(
        f"Đối sánh hội tụ 4 kiến trúc trên 2 miền dữ liệu ({inp_label})",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def build_convergence_markdown(all_data: Dict[str, Dict[str, Dict[str, Optional[dict]]]]) -> str:
    lines: List[str] = [
        "# Bảng Tổng Hợp Hội Tụ Huấn Luyện Các Mô Hình (100 Epochs)",
        "",
        "> Tự động trích xuất từ `training_history.json` và `test_metrics_best_miou*.json`.",
        "",
    ]
    for ds_key, ds_data in all_data.items():
        spec = DATASET_SPECS[ds_key]
        lines.append(f"## {spec['display_name']}")
        lines.append("")
        lines.append("| Kiến trúc | Đầu vào | Ep | Best Ep | Val mIoU* | Test mIoU* | Val Bld IoU | Val Bld BIoU | Loss Gap (Val−Tr) | Time (m) |")
        lines.append("| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
        for arch in ARCH_ORDER:
            a_label = ARCH_META[arch][0]
            for inp in INPUT_ORDER:
                rec = ds_data[arch].get(inp)
                if rec is None:
                    continue
                i_label = INPUT_META[inp][0]
                v_p = f"{rec['val_primary_at_best']:.2f}%" if rec["val_primary_at_best"] is not None else "—"
                t_p = f"{rec['test_primary']:.2f}%" if rec["test_primary"] is not None else "—"
                v_b = f"{rec['val_bld_iou_at_best']:.2f}%" if rec["val_bld_iou_at_best"] is not None else "—"
                v_bi = f"{rec['val_bld_biou_at_best']:.2f}%" if rec["val_bld_biou_at_best"] is not None else "—"
                if rec["final_val_loss"] is not None and rec["final_train_loss"] is not None:
                    gap = f"{rec['final_val_loss'] - rec['final_train_loss']:+.3f}"
                else:
                    gap = "—"
                tm_str = f"{rec['total_train_time_min']:.1f}" if rec["total_train_time_min"] is not None else "—"
                be_str = str(rec["best_epoch"]) if rec["best_epoch"] is not None else "—"
                lines.append(
                    f"| {a_label} | {i_label} | {rec['n_epochs']} | {be_str} | {v_p} | {t_p} | {v_b} | {v_bi} | {gap} | {tm_str} |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vẽ bộ biểu đồ đường cong huấn luyện (300 DPI) tổng hợp cho 4 kiến trúc × 4 đầu vào (Potsdam & FLAIR-HUB)."
    )
    parser.add_argument("--exp_root", type=str, default="/home/work2/datct/experiments", help="Thư mục gốc chứa các run")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["both", "potsdam", "flair"],
        default="both",
        help="Chọn bộ dữ liệu vẽ (mặc định: both)",
    )
    parser.add_argument(
        "--compare_input",
        type=str,
        choices=["gt_ndsm", "dsm", "pred_ndsm", "rgb"],
        default="gt_ndsm",
        help="Đầu vào cố định dùng để so sánh 4 kiến trúc (mặc định: gt_ndsm)",
    )
    parser.add_argument(
        "--ref_arch",
        type=str,
        choices=["convnextv2", "segformer", "unet"],
        default="convnextv2",
        help="Kiến trúc tham chiếu để vẽ so sánh 4 đầu vào (mặc định: convnextv2)",
    )
    parser.add_argument(
        "--smooth",
        type=float,
        default=0.0,
        help="Hệ số làm mượt EMA trong [0, 0.85] (mặc định 0.0 = giữ nguyên đường gốc; gợi ý 0.4–0.6 nếu muốn dịu dao động)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/home/work2/datct/experiments/training_curves_report",
        help="Thư mục lưu ảnh 300 DPI và bảng tổng hợp hội tụ",
    )
    parser.add_argument("--no_plots", action="store_true", help="Chỉ xuất bảng tổng hợp .md/.json, không vẽ biểu đồ")
    args = parser.parse_args()

    exp_root = Path(args.exp_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_list = ["potsdam", "flair"] if args.dataset == "both" else [args.dataset]
    all_data: Dict[str, Dict[str, Dict[str, Optional[dict]]]] = {}
    for ds_key in ds_list:
        all_data[ds_key] = load_dataset_histories(exp_root, ds_key)

    # 1. Xuất bảng tổng hợp hội tụ (.md & .json nhẹ không chứa mảng raw history)
    md_text = build_convergence_markdown(all_data)
    md_path = out_dir / "convergence_summary.md"
    md_path.write_text(md_text, encoding="utf-8")

    compact_json = {}
    for ds_key, ds_data in all_data.items():
        compact_json[ds_key] = {}
        for arch in ARCH_ORDER:
            compact_json[ds_key][arch] = {}
            for inp in INPUT_ORDER:
                rec = ds_data[arch].get(inp)
                if rec is not None:
                    compact_json[ds_key][arch][inp] = {k: v for k, v in rec.items() if k != "history"}
    json_path = out_dir / "convergence_summary.json"
    json_path.write_text(json.dumps(compact_json, indent=2, ensure_ascii=False), encoding="utf-8")

    saved_figs: List[Path] = []
    if not args.no_plots:
        for ds_key in ds_list:
            ds_data = all_data[ds_key]

            p1 = out_dir / f"{ds_key}_curves_4archs_compact_{args.compare_input}.png"
            if plot_4archs_compact(ds_data, ds_key, args.compare_input, p1, smooth=args.smooth):
                saved_figs.append(p1)

            p2 = out_dir / f"{ds_key}_curves_4archs_4panels_{args.compare_input}.png"
            if plot_4archs_4panels(ds_data, ds_key, args.compare_input, p2, smooth=args.smooth):
                saved_figs.append(p2)

            p3 = out_dir / f"{ds_key}_curves_4inputs_{args.ref_arch}.png"
            if plot_4inputs_on_ref_arch(ds_data, ds_key, args.ref_arch, p3, smooth=args.smooth):
                saved_figs.append(p3)

            p4 = out_dir / f"{ds_key}_curves_all15_appendix_grid.png"
            if plot_all15_appendix_grid(ds_data, ds_key, p4, smooth=args.smooth):
                saved_figs.append(p4)

        if args.dataset == "both":
            p5 = out_dir / f"both_datasets_4archs_side_by_side_{args.compare_input}.png"
            if plot_side_by_side_datasets(all_data, args.compare_input, p5, smooth=args.smooth):
                saved_figs.append(p5)

    print(f"[DONE] Đã lưu kết quả tổng hợp đường cong huấn luyện tại: {out_dir}")
    print(f"  - Bảng Markdown (.md) : {md_path}")
    print(f"  - Tóm tắt JSON (.json): {json_path}")
    for idx, fp in enumerate(saved_figs, start=1):
        print(f"  - Biểu đồ #{idx} (300 DPI): {fp}")


if __name__ == "__main__":
    main()
