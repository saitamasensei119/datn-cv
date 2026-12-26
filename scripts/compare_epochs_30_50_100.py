"""
Script tổng hợp, đối sánh định lượng và vẽ biểu đồ báo cáo (300 DPI) cho 3 mốc huấn luyện
(30 Epochs vs 50 Epochs vs 100 Epochs) trên bộ dữ liệu ISPRS Potsdam (6 lớp / 5 lớp chính).

Dữ liệu đầu vào (ưu tiên JSON nhẹ, chỉ lazy-load .pt khi thư mục cũ chưa trích xuất JSON):
1. training_history.json              -> Chuỗi theo epoch (train_loss, val_loss, val_mIoU_5cls,
                                         val_mIoU_6cls, val_building_iou, val_building_biou, val_mF1_6cls, val_OA)
2. test_metrics_best_miou5.json       -> Kết quả Test chuẩn 5 lớp chính ISPRS (14 bình đồ = 2.016 mảnh)
   (fallback: test_metrics_unet_r34_rgb_dsm.json / test_metrics_*.json)
3. test_metrics_best_building_iou.json (tùy chọn) -> Checkpoint phụ tối ưu Building IoU

Đầu ra tại --out_dir:
- potsdam_curves_compact_ep30_50_100.png  : Biểu đồ 1x2 gọn (300 DPI) cho Slide (Loss + Val mIoU 5-cls + ★ Best Ep)
- potsdam_curves_4panels_ep30_50_100.png  : Biểu đồ 2x2 chi tiết (300 DPI) cho Báo cáo
                                            (Loss, Val mIoU 5/6-cls, Val Building IoU, Val Building BIoU [fallback mF1/OA])
- potsdam_test_metrics_bar_ep30_50_100.png: Biểu đồ cột (300 DPI) IoU 6 lớp + mIoU(5) + Bld BIoU + mBIoU(5) + OA
- comparison_summary_ep30_50_100.txt      : Bảng đối sánh đầy đủ dạng text (không bị cắt trên terminal)
- comparison_summary_ep30_50_100.json     : File JSON lưu toàn bộ lịch sử nhẹ và bảng tổng hợp
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np


DEFAULT_EXPERIMENTS = [
    ("30 Epochs", "/home/work2/datct/experiments/unet_r34_rgb_dsm_ep30", "#1f77b4"),
    ("50 Epochs", "/home/work2/datct/experiments/unet_r34_rgb_dsm_ep50", "#ff7f0e"),
    ("100 Epochs", "/home/work2/datct/experiments/unet_r34_rgb_dsm_ep100", "#2ca02c"),
]


def _load_json(path: Path) -> Optional[dict]:
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _lazy_torch_load(path: Path) -> Optional[dict]:
    """Chỉ import torch khi thực sự cần đọc checkpoint .pt của run cũ chưa có JSON."""
    if not path.is_file():
        return None
    try:
        import torch  # noqa: WPS433

        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[WARN] Không thể đọc checkpoint {path}: {exc}")
        return None


def _find_primary_test_json(exp_dir: Path) -> Optional[Path]:
    preferred = [
        exp_dir / "test_metrics_best_miou5.json",
        exp_dir / "test_metrics_unet_r34_rgb_dsm.json",
        exp_dir / "test_metrics_unet_r34_rgb.json",
    ]
    for p in preferred:
        if p.is_file():
            return p
    for p in sorted(exp_dir.glob("test_metrics_*.json")):
        if "best_building_iou" not in p.name:
            return p
    return None


def load_experiment_data(exp_dir: Path) -> dict:
    """
    Đọc lịch sử huấn luyện & kết quả Test với ưu tiên tuyệt đối:
      - History: training_history.json -> fallback checkpoints/last_checkpoint.pt
      - Best Epoch: test_metrics['best_epoch'] -> checkpoints/best_miou5.pt
                    -> argmax(val_mIoU_5cls) -> legacy best_unet_resnet34_rgb*.pt / argmax(val_mIoU_6cls)
    """
    data = {
        "dir": str(exp_dir),
        "exists": exp_dir.exists(),
        "history": None,
        "last_epoch": None,
        "total_train_time_min": None,
        "best_epoch": None,
        "best_epoch_source": None,
        "best_metric_key": "val_mIoU_5cls",
        "best_val_miou_5cls": None,
        "best_val_miou_6cls": None,
        "test_metrics": None,
        "test_metrics_path": None,
        "best_building_test_metrics": None,
    }
    if not exp_dir.exists():
        return data

    # 1. Đọc kết quả đánh giá trên tập Test (ưu tiên best_miou5)
    t_path = _find_primary_test_json(exp_dir)
    if t_path is not None:
        data["test_metrics"] = _load_json(t_path)
        data["test_metrics_path"] = str(t_path)

    mbld = _load_json(exp_dir / "test_metrics_best_building_iou.json")
    if mbld is not None:
        data["best_building_test_metrics"] = mbld

    # 2. Đọc history (ưu tiên training_history.json để không cần torch)
    history_json_path = exp_dir / "training_history.json"
    last_ckpt_path = exp_dir / "checkpoints" / "last_checkpoint.pt"

    h_obj = _load_json(history_json_path)
    if h_obj is not None:
        data["history"] = h_obj.get("history")
        data["last_epoch"] = h_obj.get("last_epoch")
        data["best_val_miou_5cls"] = h_obj.get("best_val_miou5")
        data["best_val_miou_6cls"] = h_obj.get("best_val_miou6", h_obj.get("best_val_miou"))
        data["total_train_time_min"] = h_obj.get("total_train_time_min")
    elif last_ckpt_path.is_file():
        ckpt = _lazy_torch_load(last_ckpt_path)
        if ckpt is not None:
            data["history"] = ckpt.get("history")
            data["last_epoch"] = ckpt.get("epoch")
            data["best_val_miou_5cls"] = ckpt.get("best_val_miou5")
            data["best_val_miou_6cls"] = ckpt.get("best_val_miou")
            t_sec = ckpt.get("total_train_time_sec")
            if t_sec is not None:
                data["total_train_time_min"] = round(float(t_sec) / 60.0, 2)
            # Lưu cache training_history.json nhẹ để các lần sau đọc tức thì
            if data["history"] is not None and not history_json_path.exists():
                try:
                    with open(history_json_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "last_epoch": data["last_epoch"],
                                "best_val_miou5": data["best_val_miou_5cls"],
                                "best_val_miou6": data["best_val_miou_6cls"],
                                "total_train_time_min": data["total_train_time_min"],
                                "history": data["history"],
                            },
                            f,
                            indent=2,
                            ensure_ascii=False,
                        )
                except Exception:
                    pass

    # Bổ sung thời gian train từ test_metrics['efficiency'] nếu history chưa có
    tm = data["test_metrics"] or {}
    if data["total_train_time_min"] is None:
        eff = tm.get("efficiency") or {}
        if "total_train_time_min" in eff:
            data["total_train_time_min"] = eff["total_train_time_min"]
        elif "total_train_time_sec" in eff:
            data["total_train_time_min"] = round(float(eff["total_train_time_sec"]) / 60.0, 2)
        elif data["history"] and data["history"].get("epoch_time_sec"):
            data["total_train_time_min"] = round(float(sum(data["history"]["epoch_time_sec"])) / 60.0, 2)

    # 3. Xác định best_epoch khớp 100% với checkpoint đánh giá Test (best_miou5)
    hist = data["history"] or {}
    has_v5 = bool(hist.get("val_mIoU_5cls"))
    has_v6 = bool(hist.get("val_mIoU_6cls"))

    if isinstance(tm.get("best_epoch"), (int, float)) and int(tm["best_epoch"]) >= 1:
        data["best_epoch"] = int(tm["best_epoch"])
        data["best_epoch_source"] = "test_metrics_json"
        data["best_metric_key"] = "val_mIoU_5cls" if has_v5 else "val_mIoU_6cls"
    else:
        best_miou5_ckpt = exp_dir / "checkpoints" / "best_miou5.pt"
        if best_miou5_ckpt.is_file():
            b_ckpt = _lazy_torch_load(best_miou5_ckpt)
            if b_ckpt and b_ckpt.get("epoch") is not None:
                data["best_epoch"] = int(b_ckpt["epoch"])
                data["best_epoch_source"] = "best_miou5.pt"
                data["best_metric_key"] = "val_mIoU_5cls" if has_v5 else "val_mIoU_6cls"

    if data["best_epoch"] is None and has_v5:
        arr = hist["val_mIoU_5cls"]
        best_idx = int(np.argmax(arr))
        data["best_epoch"] = best_idx + 1
        data["best_val_miou_5cls"] = float(arr[best_idx])
        data["best_epoch_source"] = "argmax_val_mIoU_5cls"
        data["best_metric_key"] = "val_mIoU_5cls"

    if data["best_epoch"] is None:
        for leg_name in ("best_unet_resnet34_rgb_dsm.pt", "best_unet_resnet34_rgb.pt"):
            leg_path = exp_dir / "checkpoints" / leg_name
            if leg_path.is_file():
                b_ckpt = _lazy_torch_load(leg_path)
                if b_ckpt and b_ckpt.get("epoch") is not None:
                    data["best_epoch"] = int(b_ckpt["epoch"])
                    data["best_epoch_source"] = leg_name
                    data["best_metric_key"] = "val_mIoU_6cls"
                    break

    if data["best_epoch"] is None and has_v6:
        arr = hist["val_mIoU_6cls"]
        best_idx = int(np.argmax(arr))
        data["best_epoch"] = best_idx + 1
        data["best_val_miou_6cls"] = float(arr[best_idx])
        data["best_epoch_source"] = "argmax_val_mIoU_6cls"
        data["best_metric_key"] = "val_mIoU_6cls"

    # Đồng bộ giá trị best_val_miou_5cls/6cls tại đúng best_epoch nếu còn thiếu
    if data["best_epoch"] is not None:
        ep_i = data["best_epoch"] - 1
        if has_v5 and 0 <= ep_i < len(hist["val_mIoU_5cls"]) and data["best_val_miou_5cls"] is None:
            data["best_val_miou_5cls"] = float(hist["val_mIoU_5cls"][ep_i])
        if has_v6 and 0 <= ep_i < len(hist["val_mIoU_6cls"]) and data["best_val_miou_6cls"] is None:
            data["best_val_miou_6cls"] = float(hist["val_mIoU_6cls"][ep_i])

    return data


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.32)


def _import_plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện `matplotlib` để vẽ biểu đồ. Chạy trên Server hoặc thêm `--no_plots`."
        ) from exc


def plot_compact_2panel_curves(
    runs: list[tuple[str, dict, str]],
    out_path: Path,
    title: str,
) -> bool:
    """Biểu đồ 1x2 gọn (300 DPI) cho Slide: Trái = Loss, Phải = Val mIoU 5-cls ISPRS + ★ Best Epoch."""
    if not any(info.get("history") for _, info, _ in runs):
        return False

    plt = _import_plt()
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.6))

    # --- Panel trái: Train & Val Loss ---
    ax0 = axes[0]
    for label, info, color in runs:
        hist = info.get("history")
        if not hist or not hist.get("train_loss"):
            continue
        ep = np.arange(1, len(hist["train_loss"]) + 1)
        ax0.plot(ep, hist["train_loss"], color=color, linestyle="-", linewidth=2.1, label=f"{label} (Train)")
        if hist.get("val_loss"):
            ep_v = np.arange(1, len(hist["val_loss"]) + 1)
            ax0.plot(ep_v, hist["val_loss"], color=color, linestyle="--", linewidth=1.8, alpha=0.85, label=f"{label} (Val)")
    ax0.set_title("Hàm mất mát (0.5 CE + 0.5 Macro Soft Dice)", fontsize=11.5, fontweight="bold", pad=8)
    ax0.set_xlabel("Epoch", fontsize=10.5)
    ax0.set_ylabel("Loss", fontsize=10.5)
    _style_axis(ax0)
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.8, frameon=True)

    # --- Panel phải: Val mIoU 5-cls ISPRS + ★ Best Epoch ---
    ax1 = axes[1]
    for label, info, color in runs:
        hist = info.get("history")
        if not hist:
            continue
        m_key = info.get("best_metric_key") or "val_mIoU_5cls"
        series = hist.get(m_key) or hist.get("val_mIoU_5cls") or hist.get("val_mIoU_6cls")
        if not series:
            continue
        ep = np.arange(1, len(series) + 1)
        ax1.plot(ep, series, color=color, linestyle="-", linewidth=2.2, label=f"{label} — Val mIoU(5)")

        best_ep = info.get("best_epoch")
        if best_ep is not None and 1 <= best_ep <= len(series):
            best_val = series[best_ep - 1]
            ax1.scatter(
                [best_ep],
                [best_val],
                color=color,
                marker="*",
                s=210,
                zorder=6,
                edgecolors="black",
                linewidths=0.75,
                label=f"★ {label}: Ep {best_ep} ({best_val:.2f}%)",
            )
    ax1.set_title("Validation mIoU 5 lớp chính ISPRS & Đỉnh Best Checkpoint", fontsize=11.5, fontweight="bold", pad=8)
    ax1.set_xlabel("Epoch", fontsize=10.5)
    ax1.set_ylabel("Val mIoU 5-cls (%)", fontsize=10.5)
    _style_axis(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.8, frameon=True)

    fig.suptitle(f"So sánh hội tụ 30 vs 50 vs 100 Epochs | {title}", fontsize=13.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_detailed_4panel_curves(
    runs: list[tuple[str, dict, str]],
    out_path: Path,
    title: str,
) -> bool:
    """
    Biểu đồ 2x2 chi tiết (300 DPI) cho Quyển ĐATN:
      [0,0] Train & Val Loss
      [0,1] Val mIoU 5-cls ISPRS (liền + ★) & Val mIoU 6-cls (đứt)
      [1,0] Val Building IoU (%) [tự động fallback -> Val mF1 6-cls nếu <2 run có dữ liệu]
      [1,1] Val Building BIoU 5px (%) [tự động fallback -> Val OA nếu <2 run có dữ liệu]
    """
    if not any(info.get("history") for _, info, _ in runs):
        return False

    plt = _import_plt()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))

    # [0,0] Loss
    ax = axes[0, 0]
    for label, info, color in runs:
        hist = info.get("history")
        if not hist or not hist.get("train_loss"):
            continue
        ep = np.arange(1, len(hist["train_loss"]) + 1)
        ax.plot(ep, hist["train_loss"], color=color, linestyle="-", linewidth=2.0, label=f"{label} - Train")
        if hist.get("val_loss"):
            ax.plot(
                np.arange(1, len(hist["val_loss"]) + 1),
                hist["val_loss"],
                color=color,
                linestyle="--",
                linewidth=1.7,
                alpha=0.85,
                label=f"{label} - Val",
            )
    ax.set_title("(a) Hàm mất mát (0.5 CE + 0.5 Macro Soft Dice)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    _style_axis(ax)
    ax.legend(fontsize=8.5, ncol=2, loc="upper right", frameon=True)

    # [0,1] Val mIoU 5-cls & 6-cls + ★ Best Epoch
    ax = axes[0, 1]
    for label, info, color in runs:
        hist = info.get("history")
        if not hist:
            continue
        if hist.get("val_mIoU_5cls"):
            ep5 = np.arange(1, len(hist["val_mIoU_5cls"]) + 1)
            ax.plot(ep5, hist["val_mIoU_5cls"], color=color, linestyle="-", linewidth=2.1, label=f"{label} - mIoU 5-cls")
        if hist.get("val_mIoU_6cls"):
            ep6 = np.arange(1, len(hist["val_mIoU_6cls"]) + 1)
            ax.plot(ep6, hist["val_mIoU_6cls"], color=color, linestyle="--", linewidth=1.4, alpha=0.65, label=f"{label} - mIoU 6-cls")
        best_ep = info.get("best_epoch")
        m_key = info.get("best_metric_key") or "val_mIoU_5cls"
        series = hist.get(m_key) or hist.get("val_mIoU_5cls") or hist.get("val_mIoU_6cls")
        if best_ep is not None and series and 1 <= best_ep <= len(series):
            bv = series[best_ep - 1]
            ax.scatter(
                [best_ep],
                [bv],
                color=color,
                marker="*",
                s=200,
                zorder=6,
                edgecolors="black",
                linewidths=0.75,
                label=f"★ {label}: Ep {best_ep} ({bv:.2f}%)",
            )
    ax.set_title("(b) Validation mIoU (5 lớp ISPRS nét liền, 6 lớp nét đứt)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mIoU (%)")
    _style_axis(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.0, frameon=True)

    # Kiểm tra đủ >= 2 run có val_building_iou / val_building_biou hay không
    n_bld_iou = sum(1 for _, inf, _ in runs if (inf.get("history") or {}).get("val_building_iou"))
    n_bld_biou = sum(1 for _, inf, _ in runs if (inf.get("history") or {}).get("val_building_biou"))

    # [1,0] Val Building IoU (fallback -> Val mF1 6-cls)
    ax = axes[1, 0]
    key_10 = "val_building_iou" if n_bld_iou >= 2 else "val_mF1_6cls"
    title_10 = "(c) Validation Building IoU (%)" if key_10 == "val_building_iou" else "(c) Validation Mean F1-Score (6 lớp)"
    ylabel_10 = "Building IoU (%)" if key_10 == "val_building_iou" else "mF1 (%)"
    for label, info, color in runs:
        hist = info.get("history") or {}
        vals = hist.get(key_10)
        if not vals:
            continue
        ep = np.arange(1, len(vals) + 1)
        ax.plot(ep, vals, color=color, linestyle="-", linewidth=2.1, label=label)
        best_ep = info.get("best_epoch")
        if best_ep is not None and 1 <= best_ep <= len(vals):
            ax.scatter([best_ep], [vals[best_ep - 1]], color=color, marker="*", s=160, zorder=6, edgecolors="black", linewidths=0.7)
    ax.set_title(title_10, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel_10)
    _style_axis(ax)
    ax.legend(fontsize=9.2, loc="lower right", frameon=True)

    # [1,1] Val Building BIoU (fallback -> Val OA)
    ax = axes[1, 1]
    key_11 = "val_building_biou" if n_bld_biou >= 2 else "val_OA"
    title_11 = "(d) Validation Building BIoU — Dải biên 5px (%)" if key_11 == "val_building_biou" else "(d) Validation Overall Accuracy (OA %)"
    ylabel_11 = "Building BIoU (%)" if key_11 == "val_building_biou" else "Overall Accuracy (%)"
    for label, info, color in runs:
        hist = info.get("history") or {}
        vals = hist.get(key_11)
        if not vals:
            continue
        ep = np.arange(1, len(vals) + 1)
        ax.plot(ep, vals, color=color, linestyle="-", linewidth=2.1, label=label)
        best_ep = info.get("best_epoch")
        if best_ep is not None and 1 <= best_ep <= len(vals):
            ax.scatter([best_ep], [vals[best_ep - 1]], color=color, marker="*", s=160, zorder=6, edgecolors="black", linewidths=0.7)
    ax.set_title(title_11, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel_11)
    _style_axis(ax)
    ax.legend(fontsize=9.2, loc="lower right", frameon=True)

    fig.suptitle(f"Phân tích chi tiết hội tụ 30 vs 50 vs 100 Epochs | {title}", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=2.6)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_test_metrics_bar_chart(
    runs: list[tuple[str, dict, str]],
    out_path: Path,
    title: str,
) -> bool:
    """Biểu đồ cột (300 DPI) đối sánh IoU 6 lớp + mIoU(5) + Building BIoU (5px) + mBIoU(5) + OA trên tập Test."""
    valid_runs = [(lbl, info, col) for lbl, info, col in runs if info.get("test_metrics") is not None]
    if not valid_runs:
        return False

    plt = _import_plt()
    first_test = valid_runs[0][1]["test_metrics"]
    class_names = [c["name"] for c in first_test["per_class"]]

    has_biou = all(
        "mBIoU_5_foreground_classes" in info["test_metrics"]
        and len(info["test_metrics"].get("per_class", [])) > 1
        and "biou" in info["test_metrics"]["per_class"][1]
        for _, info, _ in valid_runs
    )

    summary_labels = ["mIoU (5-cls)", "mIoU (6-cls)"]
    if has_biou:
        summary_labels += ["Bld BIoU (5px)", "mBIoU (5-cls)"]
    summary_labels += ["mF1 (6-cls)", "OA"]

    categories = class_names + summary_labels
    x = np.arange(len(categories))
    width = 0.78 / max(len(valid_runs), 1)

    fig, ax = plt.subplots(figsize=(16.5, 6.4))
    for idx, (label, info, color) in enumerate(valid_runs):
        tm = info["test_metrics"]
        vals = [c["iou"] for c in tm["per_class"]] + [
            tm["mIoU_5_foreground_classes"],
            tm["mIoU_all_6_classes"],
        ]
        if has_biou:
            vals += [
                tm["per_class"][1]["biou"],
                tm["mBIoU_5_foreground_classes"],
            ]
        vals += [
            tm["mF1_all_6_classes"],
            tm["overall_accuracy"],
        ]

        offset = (idx - (len(valid_runs) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=label,
            color=color,
            alpha=0.92,
            edgecolor="black",
            linewidth=0.5,
        )
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if idx == len(valid_runs) - 1 else "normal",
            )

    ax.set_title(f"Kết quả Tập Test (14 bình đồ = 2.016 mảnh) — 30 vs 50 vs 100 Epochs | {title}", fontsize=12.2, fontweight="bold", pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=18, ha="right", fontsize=9.5)
    ax.set_ylabel("Điểm số (%)", fontsize=10.5)
    ax.set_ylim(0, 107)
    ax.axvline(len(class_names) - 0.5, color="#555555", linestyle="--", linewidth=1.2)
    ax.text(len(class_names) / 2.0 - 0.5, 102.5, "IoU từng lớp ISPRS", ha="center", va="center", fontsize=9.5, color="#444444", fontweight="bold")
    ax.text(len(class_names) + len(summary_labels) / 2.0 - 0.5, 102.5, "Chỉ số tổng hợp & Viền (BIoU 5px)", ha="center", va="center", fontsize=9.5, color="#444444", fontweight="bold")
    _style_axis(ax)
    ax.grid(True, axis="y", linestyle="--", alpha=0.32)
    ax.grid(False, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=len(valid_runs), fontsize=10, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def build_text_report(runs: list[tuple[str, dict, str]], title: str) -> str:
    lines: list[str] = []
    lines.append("=" * 134)
    lines.append(f"1. TỔNG HỢP 3 MỐC HUẤN LUYỆN (30 vs 50 vs 100 EPOCHS) — {title}")
    lines.append("=" * 134)
    lines.append(
        f"{'Cấu hình':<11} | {'BestEp':>6} | {'Val5':>6} | {'Test5':>6} | {'BldIoU':>7} | {'BldBIoU':>7} | "
        f"{'Bld F1':>6} | {'Bld P/R':>11} | {'mBIoU5':>6} | {'mIoU6':>6} | {'OA':>6} | {'Time(m)':>7}"
    )
    lines.append("-" * 134)

    for label, info, _ in runs:
        tm = info.get("test_metrics") or {}
        best_ep = str(info["best_epoch"]) if info.get("best_epoch") is not None else "N/A"
        v5 = f"{info['best_val_miou_5cls']:.2f}%" if info.get("best_val_miou_5cls") is not None else "N/A"
        t_min = f"{info['total_train_time_min']:.1f}" if info.get("total_train_time_min") is not None else "N/A"
        if not tm:
            lines.append(f"{label:<11} | {best_ep:>6} | {v5:>6} | CHƯA CÓ KẾT QUẢ TEST ({info['dir']})")
            continue
        bld = tm["per_class"][1] if tm.get("per_class") and len(tm["per_class"]) > 1 else {}
        b_iou = f"{bld['iou']:.2f}%" if "iou" in bld else "N/A"
        b_biou = f"{bld['biou']:.2f}%" if "biou" in bld else "N/A"
        b_f1 = f"{bld['f1']:.2f}%" if "f1" in bld else "N/A"
        b_pr = f"{bld.get('precision', 0.0):.1f}/{bld.get('recall', 0.0):.1f}" if "precision" in bld else "N/A"
        t5 = f"{tm['mIoU_5_foreground_classes']:.2f}%" if "mIoU_5_foreground_classes" in tm else "N/A"
        tb5 = f"{tm['mBIoU_5_foreground_classes']:.2f}%" if "mBIoU_5_foreground_classes" in tm else "N/A"
        t6 = f"{tm['mIoU_all_6_classes']:.2f}%" if "mIoU_all_6_classes" in tm else "N/A"
        oa = f"{tm['overall_accuracy']:.2f}%" if "overall_accuracy" in tm else "N/A"
        lines.append(
            f"{label:<11} | {best_ep:>6} | {v5:>6} | {t5:>6} | {b_iou:>7} | {b_biou:>7} | "
            f"{b_f1:>6} | {b_pr:>11} | {tb5:>6} | {t6:>6} | {oa:>6} | {t_min:>7}"
        )
    lines.append("=" * 134)

    # Bảng 2: Chi tiết từng lớp trên tập Test
    valid_test_runs = [(lbl, info) for lbl, info, _ in runs if info.get("test_metrics") is not None]
    if valid_test_runs:
        lines.append("")
        lines.append("2. SO SÁNH IoU (%), BIoU - VIỀN 5px (%) VÀ F1 (%) TỪNG LỚP TRÊN TẬP TEST (14 BÌNH ĐỒ = 2.016 MẢNH)")
        lines.append("-" * 134)
        header = f"{'ID':<3} | {'Tên lớp (ISPRS)':<20}"
        for lbl, _ in valid_test_runs:
            header += f" | {lbl + ' IoU / BIoU / F1':>27}"
        if len(valid_test_runs) == 3:
            header += f" | {'ΔIoU(50-30)':>11} | {'ΔIoU(100-50)':>12}"
        lines.append(header)
        lines.append("-" * 134)
        n_cls = len(valid_test_runs[0][1]["test_metrics"]["per_class"])
        for cls_idx in range(n_cls):
            c0 = valid_test_runs[0][1]["test_metrics"]["per_class"][cls_idx]
            row_str = f"{c0['class_id']:<3} | {c0['name']:<20}"
            ious = []
            for _, info in valid_test_runs:
                c_item = info["test_metrics"]["per_class"][cls_idx]
                ious.append(c_item["iou"])
                biou_str = f"{c_item['biou']:>6.2f}%" if "biou" in c_item else "    N/A"
                row_str += f" | {c_item['iou']:>6.2f}% / {biou_str} / {c_item['f1']:>6.2f}%"
            if len(ious) == 3:
                row_str += f" | {ious[1] - ious[0]:>+10.2f}% | {ious[2] - ious[1]:>+11.2f}%"
            lines.append(row_str)
        lines.append("-" * 134)

    # Bảng 3: Checkpoint phụ Best Building IoU (nếu có)
    has_bld_ckpt = any(info.get("best_building_test_metrics") is not None for _, info, _ in runs)
    if has_bld_ckpt:
        lines.append("")
        lines.append("=" * 98)
        lines.append("3. CHECKPOINT PHỤ: BEST BUILDING IoU (TRỌNG TÂM TÒA NHÀ)")
        lines.append("=" * 98)
        lines.append(
            f"{'Cấu hình':<11} | {'BestEp':>6} | {'Test mIoU(5)':>12} | {'Bld IoU':>8} | {'Bld BIoU':>8} | {'mBIoU(5)':>8} | {'OA':>7}"
        )
        lines.append("-" * 98)
        for label, info, _ in runs:
            mb = info.get("best_building_test_metrics")
            if not mb:
                lines.append(f"{label:<11} | CHƯA CÓ")
                continue
            bld = mb["per_class"][1] if mb.get("per_class") and len(mb["per_class"]) > 1 else {}
            b_biou = f"{bld['biou']:>7.2f}%" if "biou" in bld else "    N/A"
            mb5 = f"{mb['mBIoU_5_foreground_classes']:>7.2f}%" if "mBIoU_5_foreground_classes" in mb else "    N/A"
            lines.append(
                f"{label:<11} | {str(mb.get('best_epoch', 'N/A')):>6} | {mb['mIoU_5_foreground_classes']:>11.2f}% | "
                f"{bld.get('iou', 0.0):>7.2f}% | {b_biou} | {mb5} | {mb['overall_accuracy']:>6.2f}%"
            )
        lines.append("=" * 98)

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description="So sánh và vẽ biểu đồ 300 DPI cho 3 mốc huấn luyện 30, 50, 100 Epochs trên ISPRS Potsdam"
    )
    parser.add_argument(
        "--ep30_dir",
        type=str,
        default="/home/work2/datct/experiments/unet_r34_rgb_dsm_ep30",
        help="Thư mục kết quả 30 Epochs",
    )
    parser.add_argument(
        "--ep50_dir",
        type=str,
        default="/home/work2/datct/experiments/unet_r34_rgb_dsm_ep50",
        help="Thư mục kết quả 50 Epochs",
    )
    parser.add_argument(
        "--ep100_dir",
        type=str,
        default="/home/work2/datct/experiments/unet_r34_rgb_dsm_ep100",
        help="Thư mục kết quả 100 Epochs",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/home/work2/datct/experiments/comparison_ep30_50_100",
        help="Thư mục lưu biểu đồ (.png 300 DPI) và bảng tổng hợp (.txt / .json)",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Dual-Encoder U-Net (ResNet-34) RGB + DSM — ISPRS Potsdam",
        help="Tiêu đề mô hình/cấu hình hiển thị trên biểu đồ và báo cáo",
    )
    parser.add_argument(
        "--no_plots",
        action="store_true",
        help="Chỉ xuất bảng .txt và .json, bỏ qua vẽ biểu đồ",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("30 Epochs", Path(args.ep30_dir), "#1f77b4"),
        ("50 Epochs", Path(args.ep50_dir), "#ff7f0e"),
        ("100 Epochs", Path(args.ep100_dir), "#2ca02c"),
    ]

    runs = []
    summary_payload = {"title": args.title, "runs": {}}
    for label, path, color in configs:
        info = load_experiment_data(path)
        runs.append((label, info, color))
        summary_payload["runs"][label] = info

    # 1. Lưu báo cáo .txt và .json
    report_text = build_text_report(runs, args.title)
    summary_txt_path = out_dir / "comparison_summary_ep30_50_100.txt"
    with open(summary_txt_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    summary_json_path = out_dir / "comparison_summary_ep30_50_100.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print(report_text)

    # 2. Vẽ 3 biểu đồ 300 DPI (nếu không bật --no_plots)
    saved_figs: list[Path] = []
    if not args.no_plots:
        compact_curve_path = out_dir / "potsdam_curves_compact_ep30_50_100.png"
        if plot_compact_2panel_curves(runs, compact_curve_path, args.title):
            saved_figs.append(compact_curve_path)

        full_curve_path = out_dir / "potsdam_curves_4panels_ep30_50_100.png"
        if plot_detailed_4panel_curves(runs, full_curve_path, args.title):
            saved_figs.append(full_curve_path)

        test_bar_path = out_dir / "potsdam_test_metrics_bar_ep30_50_100.png"
        if plot_test_metrics_bar_chart(runs, test_bar_path, args.title):
            saved_figs.append(test_bar_path)

    print(f"[DONE] Đã lưu kết quả tại thư mục: {out_dir}")
    print(f"  - Báo cáo đầy đủ (.txt) : {summary_txt_path}")
    print(f"  - Số liệu tóm tắt (.json): {summary_json_path}")
    for idx, fp in enumerate(saved_figs, start=1):
        print(f"  - Biểu đồ #{idx} (300 DPI) : {fp}")


if __name__ == "__main__":
    main()
