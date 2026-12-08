"""
Script tổng hợp, đối sánh định lượng và vẽ biểu đồ kết hợp 3 mốc huấn luyện
(30 Epochs vs 50 Epochs vs 100 Epochs) cho mô hình Dual-Encoder U-Net (ResNet-34) RGB + DSM.

Dữ liệu đầu vào được trích xuất tự động từ mỗi thư mục thực nghiệm:
1. checkpoints/last_checkpoint.pt          -> Lấy dict `history` (train_loss, val_loss, val_mIoU_6cls, val_mIoU_5cls, val_mF1_6cls, val_OA)
2. checkpoints/best_unet_resnet34_rgb_dsm.pt -> Lấy `epoch` đạt đỉnh Validation và `best_val_miou`
3. test_metrics_unet_r34_rgb_dsm.json      -> Lấy kết quả đánh giá trên tập Test (14 bình đồ = 2.016 mảnh)

Đầu ra:
- comparison_training_curves_ep30_50_100.png : Biểu đồ kết hợp quá trình hội tụ Loss & Validation Metrics (giống bố cục training_curves_unet_r34_rgb_dsm.png)
- comparison_test_iou_ep30_50_100.png        : Biểu đồ cột so sánh IoU từng lớp và mIoU trên tập Test giữa 30 / 50 / 100 Epochs
- comparison_summary_ep30_50_100.json        : File JSON lưu toàn bộ lịch sử nhẹ ( vài KB) và bảng tổng hợp
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


DEFAULT_EXPERIMENTS = [
    ("30 Epochs", "/home/work2/datct/experiments/unet_r34_rgb_dsm_ep30", "#1f77b4"),
    ("50 Epochs", "/home/work2/datct/experiments/unet_r34_rgb_dsm_ep50", "#ff7f0e"),
    ("100 Epochs", "/home/work2/datct/experiments/unet_r34_rgb_dsm_ep100", "#2ca02c"),
]


def load_experiment_data(exp_dir: Path) -> dict:
    """Đọc lịch sử huấn luyện từ last_checkpoint.pt (hoặc history.json) và kết quả Test từ JSON."""
    data = {
        "dir": str(exp_dir),
        "exists": exp_dir.exists(),
        "history": None,
        "best_epoch": None,
        "best_val_miou_6cls": None,
        "best_val_metrics": None,
        "test_metrics": None,
    }
    if not exp_dir.exists():
        return data

    # 1. Đọc history từ last_checkpoint.pt (hoặc training_history.json nếu đã trích xuất)
    history_json_path = exp_dir / "training_history.json"
    last_ckpt_path = exp_dir / "checkpoints" / "last_checkpoint.pt"
    best_ckpt_path = exp_dir / "checkpoints" / "best_unet_resnet34_rgb_dsm.pt"
    if not best_ckpt_path.exists():
        # Dự phòng cho nhánh chỉ RGB nếu người dùng trỏ vào thư mục RGB
        alt_best = exp_dir / "checkpoints" / "best_unet_resnet34_rgb.pt"
        if alt_best.exists():
            best_ckpt_path = alt_best

    if last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        data["history"] = ckpt.get("history")
        data["best_val_miou_6cls"] = ckpt.get("best_val_miou")
        # Lưu ra file training_history.json nhẹ (vài KB) để lần sau đọc nhanh hoặc tải về máy cá nhân
        if data["history"] is not None and not history_json_path.exists():
            try:
                with open(history_json_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "last_epoch": ckpt.get("epoch"),
                            "best_val_miou": ckpt.get("best_val_miou"),
                            "history": data["history"],
                        },
                        f,
                        indent=2,
                        ensure_ascii=False,
                    )
            except Exception:
                pass
    elif history_json_path.exists():
        with open(history_json_path, "r", encoding="utf-8") as f:
            h_obj = json.load(f)
            data["history"] = h_obj.get("history")
            data["best_val_miou_6cls"] = h_obj.get("best_val_miou")

    # 2. Đọc thông tin epoch đạt đỉnh từ best_checkpoint
    if best_ckpt_path.exists():
        b_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        data["best_epoch"] = b_ckpt.get("epoch")
        data["best_val_miou_6cls"] = b_ckpt.get("best_val_miou", data["best_val_miou_6cls"])
        data["best_val_metrics"] = b_ckpt.get("metrics")
    elif data["history"] and data["history"].get("val_mIoU_6cls"):
        val_arr = data["history"]["val_mIoU_6cls"]
        best_idx = int(np.argmax(val_arr))
        data["best_epoch"] = best_idx + 1
        data["best_val_miou_6cls"] = float(val_arr[best_idx])

    # 3. Đọc kết quả đánh giá trên tập Test
    test_json_candidates = [
        exp_dir / "test_metrics_unet_r34_rgb_dsm.json",
        exp_dir / "test_metrics_unet_r34_rgb.json",
    ]
    for t_path in test_json_candidates:
        if t_path.exists():
            with open(t_path, "r", encoding="utf-8") as f:
                data["test_metrics"] = json.load(f)
            break

    return data


def plot_combined_training_curves(runs: list[tuple[str, dict, str]], out_path: Path):
    """
    Vẽ biểu đồ kết hợp cả 3 cấu hình (30, 50, 100 Epochs):
    - Hàng 1 (2 biểu đồ lớn giống hệt bố cục training_curves_unet_r34_rgb_dsm.png):
        + Trái: Train Loss (nét liền) & Val Loss (nét đứt) của cả 3 trường hợp 30 / 50 / 100 Epochs
        + Phải: Val mIoU 5-cls ISPRS (nét liền) & Val mIoU 6-cls (nét đứt) + đánh dấu sao (★) tại Best Epoch
    - Hàng 2 (2 biểu đồ chi tiết bổ trợ):
        + Trái: Val Mean F1-Score (6 lớp) theo Epoch
        + Phải: Val Overall Accuracy (OA %) theo Epoch
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))

    # --- Ô [0, 0]: Train Loss & Val Loss ---
    ax_loss = axes[0, 0]
    for label, info, color in runs:
        hist = info.get("history")
        if not hist:
            continue
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        ax_loss.plot(
            epochs,
            hist["train_loss"],
            color=color,
            linestyle="-",
            linewidth=2.0,
            label=f"{label} - Train Loss",
        )
        ax_loss.plot(
            epochs,
            hist["val_loss"],
            color=color,
            linestyle="--",
            linewidth=1.8,
            alpha=0.85,
            label=f"{label} - Val Loss",
        )
    ax_loss.set_title("Biểu đồ Hàm mất mát kết hợp (0.5 CE + 0.5 Macro Soft Dice)", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(fontsize=9, ncol=2)
    ax_loss.grid(True, alpha=0.3)

    # --- Ô [0, 1]: Val mIoU (6-cls & 5-cls ISPRS) + Đánh dấu Best Checkpoint ---
    ax_miou = axes[0, 1]
    for label, info, color in runs:
        hist = info.get("history")
        if not hist:
            continue
        epochs = np.arange(1, len(hist["val_mIoU_6cls"]) + 1)
        ax_miou.plot(
            epochs,
            hist["val_mIoU_5cls"],
            color=color,
            linestyle="-",
            linewidth=2.0,
            label=f"{label} - Val mIoU 5-cls ISPRS",
        )
        ax_miou.plot(
            epochs,
            hist["val_mIoU_6cls"],
            color=color,
            linestyle="--",
            linewidth=1.7,
            alpha=0.85,
            label=f"{label} - Val mIoU 6-cls",
        )
        best_ep = info.get("best_epoch")
        if best_ep is not None and 1 <= best_ep <= len(epochs):
            best_v6 = hist["val_mIoU_6cls"][best_ep - 1]
            ax_miou.scatter(
                [best_ep],
                [best_v6],
                color=color,
                marker="*",
                s=180,
                zorder=6,
                edgecolors="black",
                linewidths=0.7,
                label=f"★ Đỉnh {label}: Ep {best_ep} ({best_v6:.2f}%)",
            )
    ax_miou.set_title("Độ chính xác Validation mIoU (5 lớp ISPRS & 6 lớp)", fontsize=12, fontweight="bold")
    ax_miou.set_xlabel("Epoch")
    ax_miou.set_ylabel("mIoU (%)")
    ax_miou.legend(fontsize=8.5, loc="lower right")
    ax_miou.grid(True, alpha=0.3)

    # --- Ô [1, 0]: Val mF1 6-cls ---
    ax_f1 = axes[1, 0]
    for label, info, color in runs:
        hist = info.get("history")
        if not hist:
            continue
        epochs = np.arange(1, len(hist["val_mF1_6cls"]) + 1)
        ax_f1.plot(epochs, hist["val_mF1_6cls"], color=color, linestyle="-", linewidth=2.0, label=f"{label} - Val mF1 (6-cls)")
    ax_f1.set_title("Biểu đồ Validation Mean F1-Score (6 lớp)", fontsize=12, fontweight="bold")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("mF1 (%)")
    ax_f1.legend(fontsize=9.5)
    ax_f1.grid(True, alpha=0.3)

    # --- Ô [1, 1]: Val Overall Accuracy (OA) ---
    ax_oa = axes[1, 1]
    for label, info, color in runs:
        hist = info.get("history")
        if not hist:
            continue
        epochs = np.arange(1, len(hist["val_OA"]) + 1)
        ax_oa.plot(epochs, hist["val_OA"], color=color, linestyle="-", linewidth=2.0, label=f"{label} - Val OA")
    ax_oa.set_title("Biểu đồ Validation Overall Pixel Accuracy (OA)", fontsize=12, fontweight="bold")
    ax_oa.set_xlabel("Epoch")
    ax_oa.set_ylabel("Overall Accuracy (%)")
    ax_oa.legend(fontsize=9.5)
    ax_oa.grid(True, alpha=0.3)

    plt.suptitle(
        "SO SÁNH QUÁ TRÌNH HUẤN LUYỆN 30 vs 50 vs 100 EPOCHS | DUAL-ENCODER U-NET (RESNET-34) RGB + DSM",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_compact_2panel_curves(runs: list[tuple[str, dict, str]], out_path: Path):
    """
    Vẽ biểu đồ 2 khung ngang (1x2) giống 100% bố cục file `training_curves_unet_r34_rgb_dsm.png` gốc
    nhưng gộp cả 3 trường hợp (30, 50, 100 Epochs) trên cùng hệ trục.
    """
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))

    for label, info, color in runs:
        hist = info.get("history")
        if not hist:
            continue
        epochs = np.arange(1, len(hist["train_loss"]) + 1)

        # Khung trái: Train Loss (nét liền) & Val Loss (nét đứt)
        ax[0].plot(epochs, hist["train_loss"], color=color, linestyle="-", linewidth=2.0, label=f"{label} - Train Loss")
        ax[0].plot(epochs, hist["val_loss"], color=color, linestyle="--", linewidth=1.8, alpha=0.85, label=f"{label} - Val Loss")

        # Khung phải: Val mIoU 5-cls (nét liền), Val mIoU 6-cls (nét đứt), Val OA (nét chấm)
        ax[1].plot(epochs, hist["val_mIoU_5cls"], color=color, linestyle="-", linewidth=2.0, label=f"{label} - mIoU 5-cls ISPRS")
        ax[1].plot(epochs, hist["val_mIoU_6cls"], color=color, linestyle="--", linewidth=1.8, label=f"{label} - mIoU 6-cls")

        best_ep = info.get("best_epoch")
        if best_ep is not None and 1 <= best_ep <= len(epochs):
            best_v6 = hist["val_mIoU_6cls"][best_ep - 1]
            ax[1].scatter(
                [best_ep],
                [best_v6],
                color=color,
                marker="*",
                s=160,
                zorder=6,
                edgecolors="black",
                linewidths=0.7,
                label=f"★ Best {label} (Ep {best_ep}: {best_v6:.2f}%)",
            )

    ax[0].set_title("Biểu đồ Hàm mất mát (0.5 CE + 0.5 Macro Soft Dice) | 30 vs 50 vs 100 Epochs")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].legend(fontsize=8.5, ncol=2)
    ax[0].grid(True, alpha=0.3)

    ax[1].set_title("Độ chính xác Validation (Dual-UNet ResNet-34 RGB+DSM | 30 vs 50 vs 100 Epochs)")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("mIoU (%)")
    ax[1].legend(fontsize=8.2, loc="lower right")
    ax[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_test_metrics_bar_chart(runs: list[tuple[str, dict, str]], out_path: Path):
    """Vẽ biểu đồ cột đối sánh IoU từng lớp và chỉ số tổng hợp trên tập Test (14 bình đồ)."""
    valid_runs = [(lbl, info, col) for lbl, info, col in runs if info.get("test_metrics") is not None]
    if not valid_runs:
        return

    first_test = valid_runs[0][1]["test_metrics"]
    class_names = [c["name"] for c in first_test["per_class"]]
    categories = class_names + ["mIoU (5-cls ISPRS)", "mIoU (6-cls)", "mF1 (6-cls)", "OA"]

    x = np.arange(len(categories))
    width = 0.8 / max(len(valid_runs), 1)

    fig, ax = plt.subplots(figsize=(16, 6.2))
    for idx, (label, info, color) in enumerate(valid_runs):
        tm = info["test_metrics"]
        vals = [c["iou"] for c in tm["per_class"]] + [
            tm["mIoU_5_foreground_classes"],
            tm["mIoU_all_6_classes"],
            tm["mF1_all_6_classes"],
            tm["overall_accuracy"],
        ]
        offset = (idx - (len(valid_runs) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=label, color=color, alpha=0.9, edgecolor="black", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    ax.set_title("SO SÁNH KẾT QUẢ TẬP TEST (14 BÌNH ĐỒ = 2.016 MẢNH) GIỮA 30 vs 50 vs 100 EPOCHS", fontsize=12.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=18, ha="right", fontsize=9.5)
    ax.set_ylabel("Điểm số (%)")
    ax.set_ylim(0, 105)
    ax.axvline(len(class_names) - 0.5, color="gray", linestyle="--", linewidth=1.2)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="So sánh và vẽ biểu đồ kết hợp 3 mốc huấn luyện 30, 50, 100 Epochs"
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
        help="Thư mục lưu biểu đồ và bảng tổng hợp so sánh",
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
    summary_payload = {}
    for label, path, color in configs:
        info = load_experiment_data(path)
        runs.append((label, info, color))
        summary_payload[label] = info

    # 1. Vẽ biểu đồ 1x2 giống hệt file training_curves_unet_r34_rgb_dsm.png nhưng gộp cả 3 mốc
    compact_curve_path = out_dir / "training_curves_combined_ep30_50_100.png"
    plot_compact_2panel_curves(runs, compact_curve_path)

    # 2. Vẽ biểu đồ 2x2 mở rộng (thêm Val mF1 và Val OA)
    full_curve_path = out_dir / "training_curves_detailed_4panels_ep30_50_100.png"
    plot_combined_training_curves(runs, full_curve_path)

    # 3. Vẽ biểu đồ cột so sánh trên tập Test (14 bình đồ)
    test_bar_path = out_dir / "test_metrics_bar_ep30_50_100.png"
    plot_test_metrics_bar_chart(runs, test_bar_path)

    # 4. Lưu file JSON tổng hợp nhẹ
    summary_json_path = out_dir / "comparison_summary_ep30_50_100.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    # 5. In bảng tổng hợp ra màn hình (Tập trung vào Building IoU, Building BIoU & mIoU 5 lớp chính ISPRS)
    print("=" * 128)
    print("BẢNG ĐỐI SÁNH TỔNG HỢP 3 CẤU HÌNH (30 vs 50 vs 100 EPOCHS) - TRỌNG TÂM: TÒA NHÀ (IoU & BIoU) VÀ CHUẨN 5 LỚP ISPRS")
    print("=" * 128)
    print(
        f"{'Cấu hình':<12} | {'Best Ep':>7} | {'Building IoU':>13} | {'Building BIoU':>14} | {'Building F1':>12} | "
        f"{'Bld Prec/Rec':>15} | {'Test mIoU(5)':>13} | {'Test mBIoU(5)':>14} | {'Test OA':>8}"
    )
    print("-" * 128)
    for label, info, _ in runs:
        tm = info.get("test_metrics") or {}
        best_ep = str(info["best_epoch"]) if info.get("best_epoch") is not None else "N/A"
        if tm.get("per_class") and len(tm["per_class"]) > 1:
            bld = tm["per_class"][1]
            b_iou = f"{bld['iou']:.2f}%"
            b_biou = f"{bld['biou']:.2f}%" if "biou" in bld else "N/A"
            b_f1 = f"{bld['f1']:.2f}%"
            b_pr = f"{bld.get('precision', 0.0):.1f}/{bld.get('recall', 0.0):.1f}%"
        else:
            b_iou, b_biou, b_f1, b_pr = "N/A", "N/A", "N/A", "N/A"
        t_miou5 = f"{tm['mIoU_5_foreground_classes']:.2f}%" if "mIoU_5_foreground_classes" in tm else "N/A"
        t_mbiou5 = f"{tm['mBIoU_5_foreground_classes']:.2f}%" if "mBIoU_5_foreground_classes" in tm else "N/A"
        t_oa = f"{tm['overall_accuracy']:.2f}%" if "overall_accuracy" in tm else "N/A"
        print(
            f"{label:<12} | {best_ep:>7} | {b_iou:>13} | {b_biou:>14} | {b_f1:>12} | "
            f"{b_pr:>15} | {t_miou5:>13} | {t_mbiou5:>14} | {t_oa:>8}"
        )
    print("=" * 128)

    # Bảng chi tiết từng lớp trên tập Test
    valid_test_runs = [(lbl, info) for lbl, info, _ in runs if info.get("test_metrics") is not None]
    if valid_test_runs:
        print("\nSO SÁNH IoU (%), BIoU - Viền (%) VÀ F1 (%) TỪNG LỚP TRÊN TẬP TEST (14 BÌNH ĐỒ = 2.016 MẢNH):")
        print("-" * 128)
        header = f"{'ID':<3} | {'Tên lớp (ISPRS)':<22}"
        for lbl, _ in valid_test_runs:
            header += f" | {lbl + ' IoU / BIoU / F1':>30}"
        print(header)
        print("-" * 128)
        for cls_idx in range(6):
            c0 = valid_test_runs[0][1]["test_metrics"]["per_class"][cls_idx]
            row_str = f"{c0['class_id']:<3} | {c0['name']:<22}"
            for _, info in valid_test_runs:
                c_item = info["test_metrics"]["per_class"][cls_idx]
                biou_val = c_item.get("biou", 0.0)
                row_str += f" | {c_item['iou']:>7.2f}% / {biou_val:>7.2f}% / {c_item['f1']:>7.2f}%"
            print(row_str)
        print("-" * 128)

    print(f"\n[DONE] Đã lưu các biểu đồ kết hợp tại thư mục: {out_dir}")
    print(f"  1. Biểu đồ 1x2 (giống bản gốc, gộp 3 mốc) : {compact_curve_path}")
    print(f"  2. Biểu đồ 2x2 chi tiết (Loss, mIoU, F1, OA): {full_curve_path}")
    print(f"  3. Biểu đồ cột Test Per-Class IoU          : {test_bar_path}")
    print(f"  4. File JSON tổng hợp lịch sử & kết quả    : {summary_json_path}")


if __name__ == "__main__":
    main()
