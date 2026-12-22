"""
Script tổng hợp và so sánh kết quả 3 mốc huấn luyện (30 / 50 / 100 Epochs)
cho Dual-Encoder U-Net (ResNet-34) RGB + DSM trên FLAIR-HUB (12 lớp chuẩn IGN).

Tự động lưu toàn bộ bảng so sánh ra file .txt (để xem đầy đủ không bị cắt trên terminal)
và file .json gọn nhẹ.
"""

import argparse
import json
from pathlib import Path
from typing import Optional


def load_json(path: Path) -> Optional[dict]:
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def build_report(runs: list[tuple[str, Path]]) -> tuple[str, dict]:
    data = []
    for label, exp_dir in runs:
        m12 = load_json(exp_dir / "test_metrics_best_miou12.json") or load_json(
            exp_dir / "test_metrics_flair_unet_r34_rgb_dsm.json"
        )
        mbld = load_json(exp_dir / "test_metrics_best_building_iou.json")
        hist = load_json(exp_dir / "training_history.json")
        data.append((label, exp_dir, m12, mbld, hist))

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


def main():
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="So sánh kết quả 3 mốc 30 / 50 / 100 epochs trên FLAIR-HUB và xuất ra file .txt/.json"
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

    report_text, summary_json = build_report(runs)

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


if __name__ == "__main__":
    main()
