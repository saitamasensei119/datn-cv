"""
Script tổng hợp, đối sánh định lượng và vẽ bộ 4 biểu đồ báo cáo (300 DPI) cho 3 mốc huấn luyện
(30 / 50 / 100 Epochs) trên FLAIR-HUB Cross-Domain (12 lớp chuẩn IGN, 1.231 mảnh Test: D012 & D083).

Giữ nguyên toàn bộ phần xuất bảng .txt / .json và các cờ CLI cũ (--ep30, --ep50, --ep100, --out_txt,
--out_json, --append), đồng thời bổ sung bộ 4 biểu đồ 300 DPI tại --out_dir:
  1. flair_curves_compact_ep30_50_100.png          : 1x2 gọn cho Slide (Train/Val Loss + Val mIoU-12 & ★ Best Ep)
  2. flair_curves_4panels_ep30_50_100.png          : 2x2 chi tiết (Loss, mIoU-12 & Height-4, Val Bld IoU, Val Bld BIoU)
  3. flair_test_summary_and_domains_ep30_50_100.png: 1x2 Test tổng hợp (tô nổi Δ Bld BIoU) + đối sánh 2 tỉnh D012 vs D083
  4. flair_test_per_class_12cls_ep30_50_100.png    : Biểu đồ cột IoU 12 lớp IGN tách 3 nhóm (Height-4 / Ground-5 / Agri-3)
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np


RUN_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]

# Thứ tự 12 lớp IGN theo 3 nhóm chức năng (Height-4 | Ground-5 | Agri-3)
ORDERED_FLAIR_CLASS_IDS = [0, 9, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8]
FLAIR_SHORT_NAMES = {
    0: "Building",
    1: "Impervious",
    2: "Pervious",
    3: "Bare soil",
    4: "Water",
    5: "Herbaceous",
    6: "Agricultural",
    7: "Plowed",
    8: "Vineyard",
    9: "Deciduous",
    10: "Coniferous",
    11: "Brushwood",
}


def load_json(path: Path) -> Optional[dict]:
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _lazy_load_history_from_ckpt(exp_dir: Path) -> Optional[dict]:
    ckpt_path = exp_dir / "checkpoints" / "last_checkpoint.pt"
    if not ckpt_path.is_file():
        return None
    try:
        import torch  # noqa: WPS433

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt.get("history") is not None:
            return {"last_epoch": ckpt.get("epoch"), "history": ckpt.get("history")}
    except Exception as exc:
        print(f"[WARN] Không thể đọc checkpoint {ckpt_path}: {exc}")
    return None


def _find_primary_test_json(exp_dir: Path) -> Optional[dict]:
    for cand in (
        exp_dir / "test_metrics_best_miou12.json",
        exp_dir / "test_metrics_flair_unet_r34_rgb_dsm.json",
    ):
        obj = load_json(cand)
        if obj is not None:
            return obj
    for p in sorted(exp_dir.glob("test_metrics_*.json")):
        if "best_building_iou" not in p.name:
            obj = load_json(p)
            if obj is not None:
                return obj
    return None


def load_runs_data(runs: list[tuple[str, Path]]) -> list[tuple[str, Path, Optional[dict], Optional[dict], Optional[dict]]]:
    data = []
    for label, exp_dir in runs:
        m12 = _find_primary_test_json(exp_dir)
        mbld = load_json(exp_dir / "test_metrics_best_building_iou.json")
        hist = load_json(exp_dir / "training_history.json")
        if hist is None:
            hist = _lazy_load_history_from_ckpt(exp_dir)
        data.append((label, exp_dir, m12, mbld, hist))
    return data


def build_report(
    data: list[tuple[str, Path, Optional[dict], Optional[dict], Optional[dict]]]
) -> tuple[str, dict]:
    lines: list[str] = []
    summary_json: dict = {"runs": {}}

    # 1. Bảng tổng hợp chính (Best mIoU-12)
    lines.append("=" * 118)
    lines.append("1. TỔNG HỢP TEST CROSS-DOMAIN FLAIR-HUB (1.231 MẢNH: D012 & D083) — CHECKPOINT BEST mIoU-12")
    lines.append("=" * 118)
    lines.append(
        f"{'Mốc':<7} | {'BestEp':>6} | {'Val12':>6} | {'Test12':>6} | {'Gap':>6} | "
        f"{'H-4cls':>6} | {'G-5cls':>6} | {'BldIoU':>6} | {'BldBIoU':>7} | "
        f"{'mF1-12':>6} | {'OA':>6} | {'Time(m)':>7}"
    )
    lines.append("-" * 118)

    for label, exp_dir, m, mbld, hist in data:
        if not m:
            lines.append(f"{label:<7} | CHƯA CÓ KẾT QUẢ ({exp_dir})")
            summary_json["runs"][label] = {"dir": str(exp_dir), "found": False}
            continue
        vr = m.get("val_reference", {})
        eff = m.get("efficiency", {})
        lines.append(
            f"{label:<7} | {m.get('best_epoch', -1):>6} | "
            f"{vr.get('val_mIoU_12_classes', 0.0):>5.2f}% | {m['mIoU_12_classes']:>5.2f}% | "
            f"{vr.get('val_test_miou12_gap', 0.0):>+5.2f}% | "
            f"{m['mIoU_height_classes']:>5.2f}% | {m['mIoU_ground_classes']:>5.2f}% | "
            f"{m['building_iou']:>5.2f}% | {m['building_biou']:>6.2f}% | "
            f"{m['mF1_12_classes']:>5.2f}% | {m['overall_accuracy']:>5.2f}% | "
            f"{eff.get('total_train_time_min', 0.0):>7.1f}"
        )
        summary_json["runs"][label] = {
            "dir": str(exp_dir),
            "found": True,
            "best_epoch": m.get("best_epoch"),
            "val_mIoU_12": vr.get("val_mIoU_12_classes"),
            "test_mIoU_12": m["mIoU_12_classes"],
            "val_test_gap": vr.get("val_test_miou12_gap"),
            "mIoU_height_classes": m["mIoU_height_classes"],
            "mIoU_ground_classes": m["mIoU_ground_classes"],
            "building_iou": m["building_iou"],
            "building_biou": m["building_biou"],
            "mF1_12": m["mF1_12_classes"],
            "overall_accuracy": m["overall_accuracy"],
            "per_domain_test": m.get("per_domain_test", {}),
            "efficiency": eff,
            "best_building_ckpt": (
                {
                    "best_epoch": mbld.get("best_epoch"),
                    "test_mIoU_12": mbld["mIoU_12_classes"],
                    "building_iou": mbld["building_iou"],
                    "building_biou": mbld["building_biou"],
                    "mIoU_height_classes": mbld["mIoU_height_classes"],
                    "overall_accuracy": mbld["overall_accuracy"],
                }
                if mbld
                else None
            ),
            "last_epoch": hist.get("last_epoch") if hist else None,
        }

    # 2. Phân tách theo từng tỉnh Test Cross-Domain
    lines.append("")
    lines.append("=" * 94)
    lines.append("2. PHÂN TÁCH THEO TỪNG TỈNH TEST CROSS-DOMAIN (D012-2019 vs D083-2020)")
    lines.append("=" * 94)
    lines.append(
        f"{'Mốc':<7} | {'Domain':<10} | {'mIoU-12':>8} | {'Height-4':>8} | {'Bld IoU':>8} | {'Bld BIoU':>8} | {'OA':>7}"
    )
    lines.append("-" * 94)
    for label, _, m, _, _ in data:
        if not m:
            continue
        for dom, dm in sorted(m.get("per_domain_test", {}).items()):
            lines.append(
                f"{label:<7} | {dom:<10} | {dm['mIoU_12_classes']:>7.2f}% | "
                f"{dm['mIoU_height_classes']:>7.2f}% | {dm['building_iou']:>7.2f}% | "
                f"{dm['building_biou']:>7.2f}% | {dm['overall_accuracy']:>6.2f}%"
            )

    # 3. So sánh IoU chi tiết từng lớp (12 lớp chuẩn FLAIR)
    valid = [(lbl, m) for lbl, _, m, _, _ in data if m]
    if valid:
        lines.append("")
        lines.append("=" * 94)
        lines.append("3. SO SÁNH IoU (%) CHI TIẾT TỪNG LỚP (12 LỚP CHUẨN FLAIR)")
        lines.append("=" * 94)
        hdr = f"{'ID':<3} | {'Tên lớp':<20} | " + " | ".join(f"{lbl:>8}" for lbl, _ in valid)
        if len(valid) == 3:
            hdr += f" | {'Δ(50-30)':>8} | {'Δ(100-50)':>9}"
        lines.append(hdr)
        lines.append("-" * 94)

        n_cls = len(valid[0][1]["per_class"])
        per_class_table = []
        for idx in range(n_cls):
            name = valid[0][1]["per_class"][idx]["name"]
            vals = [m["per_class"][idx]["iou"] for _, m in valid]
            row = f"{idx:<3} | {name:<20} | " + " | ".join(f"{v:>7.2f}%" for v in vals)
            if len(vals) == 3:
                row += f" | {vals[1] - vals[0]:>+7.2f}% | {vals[2] - vals[1]:>+8.2f}%"
            lines.append(row)
            per_class_table.append(
                {
                    "class_id": idx,
                    "name": name,
                    "iou_by_run": {lbl: vals[i] for i, (lbl, _) in enumerate(valid)},
                }
            )
        summary_json["per_class_iou"] = per_class_table

    # 4. Checkpoint phụ: Best Building IoU
    lines.append("")
    lines.append("=" * 94)
    lines.append("4. CHECKPOINT PHỤ: BEST BUILDING IoU (TRỌNG TÂM TÒA NHÀ)")
    lines.append("=" * 94)
    lines.append(
        f"{'Mốc':<7} | {'BestEp':>6} | {'Test mIoU-12':>12} | {'Bld IoU':>8} | {'Bld BIoU':>8} | {'Height-4':>8} | {'OA':>7}"
    )
    lines.append("-" * 94)
    for label, _, _, mb, _ in data:
        if not mb:
            lines.append(f"{label:<7} | CHƯA CÓ")
            continue
        lines.append(
            f"{label:<7} | {mb.get('best_epoch', -1):>6} | {mb['mIoU_12_classes']:>11.2f}% | "
            f"{mb['building_iou']:>7.2f}% | {mb['building_biou']:>7.2f}% | "
            f"{mb['mIoU_height_classes']:>7.2f}% | {mb['overall_accuracy']:>6.2f}%"
        )

    return "\n".join(lines) + "\n", summary_json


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


def _resolve_best_epoch(m12: Optional[dict], hist_series: Optional[list]) -> Optional[int]:
    if m12 and isinstance(m12.get("best_epoch"), (int, float)) and int(m12["best_epoch"]) >= 1:
        return int(m12["best_epoch"])
    if hist_series:
        return int(np.argmax(hist_series)) + 1
    return None


def plot_flair_compact_curves(
    data: list[tuple[str, Path, Optional[dict], Optional[dict], Optional[dict]]],
    out_path: Path,
    title: str,
) -> bool:
    """Biểu đồ 1x2 gọn (300 DPI) cho Slide: Trái = Train/Val Loss, Phải = Val mIoU-12 + ★ Best Ep."""
    if not any(h and h.get("history") for _, _, _, _, h in data):
        return False

    plt = _import_plt()
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.6))

    ax0, ax1 = axes[0], axes[1]
    for idx, (label, _, m12, _, h_obj) in enumerate(data):
        if not h_obj or not h_obj.get("history"):
            continue
        hist = h_obj["history"]
        color = RUN_COLORS[idx % len(RUN_COLORS)]

        if hist.get("train_loss"):
            ep = np.arange(1, len(hist["train_loss"]) + 1)
            ax0.plot(ep, hist["train_loss"], color=color, linestyle="-", linewidth=2.1, label=f"{label} (Train)")
        if hist.get("val_loss"):
            ep_v = np.arange(1, len(hist["val_loss"]) + 1)
            ax0.plot(ep_v, hist["val_loss"], color=color, linestyle="--", linewidth=1.8, alpha=0.85, label=f"{label} (Val)")

        v12 = hist.get("val_mIoU_12")
        if v12:
            ep = np.arange(1, len(v12) + 1)
            ax1.plot(ep, v12, color=color, linestyle="-", linewidth=2.2, label=f"{label} — Val mIoU-12")
            best_ep = _resolve_best_epoch(m12, v12)
            if best_ep is not None and 1 <= best_ep <= len(v12):
                bv = v12[best_ep - 1]
                ax1.scatter(
                    [best_ep],
                    [bv],
                    color=color,
                    marker="*",
                    s=210,
                    zorder=6,
                    edgecolors="black",
                    linewidths=0.75,
                    label=f"★ {label}: Ep {best_ep} ({bv:.2f}%)",
                )

    ax0.set_title("Hàm mất mát (0.5 CE + 0.5 Macro Soft Dice)", fontsize=11.5, fontweight="bold", pad=8)
    ax0.set_xlabel("Epoch", fontsize=10.5)
    ax0.set_ylabel("Loss", fontsize=10.5)
    _style_axis(ax0)
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.8, frameon=True)

    ax1.set_title("Validation mIoU-12 & Đỉnh Best Checkpoint", fontsize=11.5, fontweight="bold", pad=8)
    ax1.set_xlabel("Epoch", fontsize=10.5)
    ax1.set_ylabel("Val mIoU-12 (%)", fontsize=10.5)
    _style_axis(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.8, frameon=True)

    fig.suptitle(f"So sánh hội tụ 30 vs 50 vs 100 Epochs | {title}", fontsize=13.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_flair_4panel_curves(
    data: list[tuple[str, Path, Optional[dict], Optional[dict], Optional[dict]]],
    out_path: Path,
    title: str,
) -> bool:
    """
    Biểu đồ 2x2 chi tiết (300 DPI) cho Quyển ĐATN:
      [0,0] Train & Val Loss
      [0,1] Val mIoU-12 (liền + ★) & Val Height-4 mIoU (đứt)
      [1,0] Val Building IoU (%)
      [1,1] Val Building BIoU 2px (%) — chứng minh độ sắc nét biên tiếp tục tăng mạnh từ 50 -> 100 ep!
    """
    if not any(h and h.get("history") for _, _, _, _, h in data):
        return False

    plt = _import_plt()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))

    # [0,0] Loss
    ax = axes[0, 0]
    for idx, (label, _, _, _, h_obj) in enumerate(data):
        if not h_obj or not h_obj.get("history"):
            continue
        hist = h_obj["history"]
        color = RUN_COLORS[idx % len(RUN_COLORS)]
        if hist.get("train_loss"):
            ax.plot(np.arange(1, len(hist["train_loss"]) + 1), hist["train_loss"], color=color, linestyle="-", linewidth=2.0, label=f"{label} - Train")
        if hist.get("val_loss"):
            ax.plot(np.arange(1, len(hist["val_loss"]) + 1), hist["val_loss"], color=color, linestyle="--", linewidth=1.7, alpha=0.85, label=f"{label} - Val")
    ax.set_title("(a) Hàm mất mát (Train nét liền, Val nét đứt)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    _style_axis(ax)
    ax.legend(fontsize=8.5, ncol=2, loc="upper right", frameon=True)

    # [0,1] Val mIoU-12 & Val Height-4
    ax = axes[0, 1]
    for idx, (label, _, m12, _, h_obj) in enumerate(data):
        if not h_obj or not h_obj.get("history"):
            continue
        hist = h_obj["history"]
        color = RUN_COLORS[idx % len(RUN_COLORS)]
        v12 = hist.get("val_mIoU_12")
        if v12:
            ep = np.arange(1, len(v12) + 1)
            ax.plot(ep, v12, color=color, linestyle="-", linewidth=2.1, label=f"{label} - mIoU-12")
            best_ep = _resolve_best_epoch(m12, v12)
            if best_ep is not None and 1 <= best_ep <= len(v12):
                bv = v12[best_ep - 1]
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
        vh = hist.get("val_mIoU_height")
        if vh:
            ax.plot(np.arange(1, len(vh) + 1), vh, color=color, linestyle="--", linewidth=1.4, alpha=0.68, label=f"{label} - Height-4")
    ax.set_title("(b) Validation mIoU-12 (nét liền) & Height-4 (nét đứt)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mIoU (%)")
    _style_axis(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.0, frameon=True)

    # [1,0] Val Building IoU
    ax = axes[1, 0]
    for idx, (label, _, m12, _, h_obj) in enumerate(data):
        if not h_obj or not h_obj.get("history"):
            continue
        hist = h_obj["history"]
        color = RUN_COLORS[idx % len(RUN_COLORS)]
        vb = hist.get("val_building_iou")
        if not vb:
            continue
        ep = np.arange(1, len(vb) + 1)
        ax.plot(ep, vb, color=color, linestyle="-", linewidth=2.1, label=label)
        best_ep = _resolve_best_epoch(m12, hist.get("val_mIoU_12"))
        if best_ep is not None and 1 <= best_ep <= len(vb):
            ax.scatter([best_ep], [vb[best_ep - 1]], color=color, marker="*", s=160, zorder=6, edgecolors="black", linewidths=0.7)
    ax.set_title("(c) Validation Building IoU (%)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Building IoU (%)")
    _style_axis(ax)
    ax.legend(fontsize=9.2, loc="lower right", frameon=True)

    # [1,1] Val Building BIoU 2px (fallback -> Val OA)
    ax = axes[1, 1]
    n_biou = sum(1 for _, _, _, _, h in data if h and (h.get("history") or {}).get("val_building_biou"))
    key_11 = "val_building_biou" if n_biou >= 1 else "val_OA"
    title_11 = "(d) Validation Building BIoU — Dải biên 2px (%)" if key_11 == "val_building_biou" else "(d) Validation Overall Accuracy (OA %)"
    ylabel_11 = "Building BIoU (%)" if key_11 == "val_building_biou" else "Overall Accuracy (%)"
    for idx, (label, _, m12, _, h_obj) in enumerate(data):
        if not h_obj or not h_obj.get("history"):
            continue
        hist = h_obj["history"]
        color = RUN_COLORS[idx % len(RUN_COLORS)]
        vals = hist.get(key_11)
        if not vals:
            continue
        ep = np.arange(1, len(vals) + 1)
        ax.plot(ep, vals, color=color, linestyle="-", linewidth=2.1, label=label)
        best_ep = _resolve_best_epoch(m12, hist.get("val_mIoU_12"))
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


def plot_flair_test_summary_and_domains(
    data: list[tuple[str, Path, Optional[dict], Optional[dict], Optional[dict]]],
    out_path: Path,
    title: str,
) -> bool:
    """
    Biểu đồ 1x2 (300 DPI):
      - Trái: Chỉ số tổng hợp Test (Val12, Test12, Height-4, Ground-5, Bld IoU, Bld BIoU 2px, OA)
              kèm hộp nhấn mạnh Δ(100-30) của Building BIoU!
      - Phải: Đối sánh Cross-Domain giữa 2 tỉnh Test (D012-2019 vs D083-2020) trên 4 chỉ số trọng tâm.
    """
    valid = [(lbl, m, RUN_COLORS[i % len(RUN_COLORS)]) for i, (lbl, _, m, _, _) in enumerate(data) if m is not None]
    if not valid:
        return False

    plt = _import_plt()
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.2), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel trái: Tổng hợp Test ---
    ax0 = axes[0]
    metrics_left = [
        ("Val\nmIoU-12", lambda m: m.get("val_reference", {}).get("val_mIoU_12_classes", 0.0)),
        ("Test\nmIoU-12", lambda m: m["mIoU_12_classes"]),
        ("Height-4\nmIoU", lambda m: m["mIoU_height_classes"]),
        ("Ground-5\nmIoU", lambda m: m["mIoU_ground_classes"]),
        ("Building\nIoU", lambda m: m["building_iou"]),
        ("Building\nBIoU (2px)", lambda m: m["building_biou"]),
        ("Overall\nAcc (OA)", lambda m: m["overall_accuracy"]),
    ]
    x0 = np.arange(len(metrics_left))
    w0 = 0.78 / max(len(valid), 1)
    biou_vals_for_delta = []

    for idx, (label, m, color) in enumerate(valid):
        vals = [fn(m) for _, fn in metrics_left]
        biou_vals_for_delta.append(m["building_biou"])
        offset = (idx - (len(valid) - 1) / 2.0) * w0
        bars = ax0.bar(x0 + offset, vals, width=w0 * 0.92, label=label, color=color, alpha=0.92, edgecolor="black", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax0.annotate(
                f"{h:.1f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if idx == len(valid) - 1 else "normal",
            )

    # Callout nổi bật bước nhảy Building BIoU từ mốc đầu -> mốc cuối
    if len(biou_vals_for_delta) >= 2:
        delta_biou = biou_vals_for_delta[-1] - biou_vals_for_delta[0]
        biou_x = 5
        biou_top = max(biou_vals_for_delta) + 7.5
        ax0.annotate(
            f"Δ({valid[-1][0]} − {valid[0][0]}): {delta_biou:+.2f}%",
            xy=(biou_x + (len(valid) - 1) / 2.0 * w0, biou_vals_for_delta[-1] + 2.5),
            xytext=(biou_x, min(biou_top + 6.0, 92.0)),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#1e8449" if delta_biou >= 0 else "#c0392b",
            bbox=dict(boxstyle="round,pad=0.3", fc="#eafaf1" if delta_biou >= 0 else "#fdedec", ec="#27ae60" if delta_biou >= 0 else "#c0392b", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#27ae60" if delta_biou >= 0 else "#c0392b", lw=1.1),
        )

    ax0.set_title("(a) Chỉ số tổng hợp trên toàn bộ tập Test (1.231 mảnh)", fontsize=11.5, fontweight="bold", pad=10)
    ax0.set_xticks(x0)
    ax0.set_xticklabels([k for k, _ in metrics_left], fontsize=8.8)
    ax0.set_ylabel("Điểm số (%)", fontsize=10.5)
    ax0.set_ylim(0, 98)
    _style_axis(ax0)
    ax0.grid(True, axis="y", linestyle="--", alpha=0.32)
    ax0.grid(False, axis="x")

    # --- Panel phải: Đối sánh theo từng tỉnh Cross-Domain ---
    ax1 = axes[1]
    domains = sorted(valid[0][1].get("per_domain_test", {}).keys())
    dom_short = {d: d.split("-")[0] for d in domains}
    dom_metric_specs = [
        ("mIoU-12", "mIoU_12_classes"),
        ("Height-4", "mIoU_height_classes"),
        ("Bld IoU", "building_iou"),
        ("Bld BIoU", "building_biou"),
    ]
    x1_labels = []
    extractors = []
    for m_lbl, m_key in dom_metric_specs:
        for d in domains:
            x1_labels.append(f"{dom_short[d]}\n{m_lbl}")
            extractors.append((d, m_key))

    if extractors:
        x1 = np.arange(len(extractors))
        w1 = 0.78 / max(len(valid), 1)
        for idx, (label, m, color) in enumerate(valid):
            pdt = m.get("per_domain_test", {})
            vals = [pdt.get(d, {}).get(mk, 0.0) for d, mk in extractors]
            offset = (idx - (len(valid) - 1) / 2.0) * w1
            bars = ax1.bar(x1 + offset, vals, width=w1 * 0.92, label=label, color=color, alpha=0.92, edgecolor="black", linewidth=0.5)
            for b in bars:
                h = b.get_height()
                ax1.annotate(
                    f"{h:.1f}",
                    xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if idx == len(valid) - 1 else "normal",
                )
        n_dom = len(domains)
        if n_dom > 0:
            for g in range(1, len(dom_metric_specs)):
                ax1.axvline(g * n_dom - 0.5, color="#888888", linestyle=":", linewidth=1.0)

        ax1.set_xticks(x1)
        ax1.set_xticklabels(x1_labels, fontsize=8.4)
        ax1.set_ylim(0, 98)
    ax1.set_title("(b) Phân tách theo tỉnh Test Cross-Domain (D012-2019 vs D083-2020)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Điểm số (%)", fontsize=10.5)
    _style_axis(ax1)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.32)
    ax1.grid(False, axis="x")

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=len(valid), fontsize=10, frameon=True)
    fig.suptitle(f"So sánh Test Cross-Domain 30 vs 50 vs 100 Epochs | {title}", fontsize=13.0, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_flair_per_class_12cls(
    data: list[tuple[str, Path, Optional[dict], Optional[dict], Optional[dict]]],
    out_path: Path,
    title: str,
) -> bool:
    """Biểu đồ cột (300 DPI) so sánh IoU 12 lớp IGN tách 3 nhóm chức năng (Height-4 | Ground-5 | Agri-3)."""
    valid = [(lbl, m, RUN_COLORS[i % len(RUN_COLORS)]) for i, (lbl, _, m, _, _) in enumerate(data) if m is not None]
    if not valid:
        return False

    plt = _import_plt()
    fig, ax = plt.subplots(figsize=(16.5, 6.2))

    # Map class_id -> iou cho từng run
    cls_ids = [cid for cid in ORDERED_FLAIR_CLASS_IDS if cid < len(valid[0][1]["per_class"])]
    labels_x = [FLAIR_SHORT_NAMES.get(cid, valid[0][1]["per_class"][cid]["name"]) for cid in cls_ids]
    x = np.arange(len(cls_ids))
    width = 0.78 / max(len(valid), 1)

    for idx, (label, m, color) in enumerate(valid):
        pc_map = {c["class_id"]: c["iou"] for c in m["per_class"]}
        vals = [pc_map.get(cid, 0.0) for cid in cls_ids]
        offset = (idx - (len(valid) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=label, color=color, alpha=0.92, edgecolor="black", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if idx == len(valid) - 1 else "normal",
            )

    # Đường phân tách 3 nhóm lớp (Height-4: 0..3 | Ground-5: 4..8 | Agri-3: 9..11)
    if len(cls_ids) == 12:
        ax.axvline(3.5, color="#555555", linestyle="--", linewidth=1.2)
        ax.axvline(8.5, color="#555555", linestyle="--", linewidth=1.2)
        ax.text(1.5, 93.5, "Nhóm Height-4 (Có độ cao)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1b4f72")
        ax.text(6.0, 93.5, "Nhóm Ground-5 (Mặt đất)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#515a5a")
        ax.text(10.0, 93.5, "Nhóm Agri-3 (Nông nghiệp)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#7d6608")

    ax.set_title(f"So sánh Test IoU (%) chi tiết 12 lớp chuẩn IGN — 30 vs 50 vs 100 Epochs | {title}", fontsize=12.4, fontweight="bold", pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x, rotation=18, ha="right", fontsize=9.5)
    ax.set_ylabel("Test IoU (%)", fontsize=10.5)
    ax.set_ylim(0, 99)
    _style_axis(ax)
    ax.grid(True, axis="y", linestyle="--", alpha=0.32)
    ax.grid(False, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=len(valid), fontsize=10, frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="So sánh 3 mốc 30 / 50 / 100 epochs trên FLAIR-HUB: xuất báo cáo .txt/.json và 4 biểu đồ 300 DPI"
    )
    parser.add_argument(
        "--ep30",
        type=str,
        default=str(project_root / "experiments" / "flair_unet_r34_rgb_dsm_ep30"),
        help="Thư mục kết quả mốc 30 epochs",
    )
    parser.add_argument(
        "--ep50",
        type=str,
        default=str(project_root / "experiments" / "flair_unet_r34_rgb_dsm_ep50"),
        help="Thư mục kết quả mốc 50 epochs",
    )
    parser.add_argument(
        "--ep100",
        type=str,
        default=str(project_root / "experiments" / "flair_unet_r34_rgb_dsm_ep100"),
        help="Thư mục kết quả mốc 100 epochs",
    )
    parser.add_argument(
        "--out_txt",
        type=str,
        default=str(project_root / "experiments" / "compare_flair_unet_r34_rgb_dsm_ep30_50_100.txt"),
        help="File .txt xuất toàn bộ bảng so sánh",
    )
    parser.add_argument(
        "--out_json",
        type=str,
        default=str(project_root / "experiments" / "compare_flair_unet_r34_rgb_dsm_ep30_50_100.json"),
        help="File .json lưu tóm tắt số liệu",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Thư mục lưu 4 biểu đồ 300 DPI (mặc định: <thư mục --out_txt>/comparison_flair_ep30_50_100_charts)",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Dual-Encoder U-Net (ResNet-34) RGB + DSM — FLAIR-HUB Cross-Domain",
        help="Tiêu đề mô hình/cấu hình hiển thị trên biểu đồ",
    )
    parser.add_argument(
        "--no_plots",
        action="store_true",
        help="Chỉ xuất bảng .txt và .json, bỏ qua vẽ biểu đồ",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Ghi nối vào cuối --out_txt thay vì ghi đè",
    )
    args = parser.parse_args()

    runs = [
        ("30 ep", Path(args.ep30)),
        ("50 ep", Path(args.ep50)),
        ("100 ep", Path(args.ep100)),
    ]

    data = load_runs_data(runs)
    report_text, summary_json = build_report(data)

    out_txt = Path(args.out_txt)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    with open(out_txt, mode, encoding="utf-8") as f:
        if args.append and out_txt.exists() and out_txt.stat().st_size > 0:
            f.write("\n")
        f.write(report_text)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    print(report_text)
    print(f"[SAVED] Báo cáo đầy đủ (.txt): {out_txt}")
    print(f"[SAVED] Số liệu tóm tắt (.json): {out_json}")

    if not args.no_plots:
        charts_dir = Path(args.out_dir) if args.out_dir else (out_txt.parent / "comparison_flair_ep30_50_100_charts")
        charts_dir.mkdir(parents=True, exist_ok=True)

        saved_figs: list[Path] = []
        f1 = charts_dir / "flair_curves_compact_ep30_50_100.png"
        if plot_flair_compact_curves(data, f1, args.title):
            saved_figs.append(f1)

        f2 = charts_dir / "flair_curves_4panels_ep30_50_100.png"
        if plot_flair_4panel_curves(data, f2, args.title):
            saved_figs.append(f2)

        f3 = charts_dir / "flair_test_summary_and_domains_ep30_50_100.png"
        if plot_flair_test_summary_and_domains(data, f3, args.title):
            saved_figs.append(f3)

        f4 = charts_dir / "flair_test_per_class_12cls_ep30_50_100.png"
        if plot_flair_per_class_12cls(data, f4, args.title):
            saved_figs.append(f4)

        print(f"[SAVED] Thư mục biểu đồ 300 DPI: {charts_dir}")
        for idx, fp in enumerate(saved_figs, start=1):
            print(f"  - Biểu đồ #{idx}: {fp}")


if __name__ == "__main__":
    main()
