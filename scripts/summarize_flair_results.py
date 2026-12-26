"""
Script tự động tổng hợp định lượng toàn bộ 19 cấu hình thực nghiệm FLAIR-HUB (12 lớp chuẩn IGN)
trên Server GPU (/home/work2/datct/experiments) ra bảng Markdown, CSV và JSON phục vụ báo cáo ĐATN:

  4 họ kiến trúc x 5 chế độ đầu vào (19 runs):
    - U-Net / Dual-UNet (ResNet-34) : RGB, RGB+DSM, RGB+GT nDSM, Train GT->Test Pred, Train Pred->Test Pred
    - SegFormer (MiT-B2)            : RGB, RGB+DSM, RGB+GT nDSM, Train GT->Test Pred, Train Pred->Test Pred
    - ConvNeXt V2-Tiny (UPerNet)    : RGB, RGB+DSM, RGB+GT nDSM, Train GT->Test Pred, Train Pred->Test Pred
    - CMX (MiT-B2 Dual-Branch)      : (dùng chung RGB của SegFormer), RGB+DSM, RGB+GT nDSM, GT->Pred, Pred->Pred

Đầu ra tại `--out_dir`:
  1. flair_summary_report.md     : Báo cáo Markdown gồm 6-7 bảng đối chứng đầy đủ
  2. flair_summary_main.csv      : Bảng phẳng toàn bộ chỉ số + Delta + Cross-Domain + Efficiency
  3. flair_summary_per_class.csv : Chi tiết 12 lớp (IoU, BIoU, F1, Precision, Recall) cho 19 cấu hình
  4. flair_summary_all19.json    : Dữ liệu JSON tổng hợp phục vụ vẽ biểu đồ / tái sử dụng

Cách chạy trên Server:
    python3 scripts/summarize_flair_results.py \
      --exp_root /home/work2/datct/experiments \
      --out_dir /home/work2/datct/experiments/flair_summary_all19 \
      --pred_ndsm_metrics data/flair_hub_512_pred_ndsm/pred_ndsm_vs_gt_metrics.json
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Bản đồ 19 thư mục thực nghiệm chuẩn trên Server (khớp 100% flair_experiments_list.txt)
FLAIR_MODEL_REGISTRY: Dict[str, Dict[str, Optional[str]]] = {
    "U-Net / Dual-UNet (ResNet-34)": {
        "rgb": "flair_unet_r34_rgb_ep100",
        "dsm": "flair_unet_r34_rgb_dsm_ep100",
        "gt_ndsm": "flair_unet_r34_rgb_ndsm_ep100",
        "gt_eval_pred": "flair_unet_r34_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_unet_r34_rgb_pred_ndsm_ep100",
    },
    "SegFormer (MiT-B2)": {
        "rgb": "flair_segformer_mit_b2_rgb_ep100",
        "dsm": "flair_segformer_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "flair_segformer_mit_b2_rgb_ndsm_ep100",
        "gt_eval_pred": "flair_segformer_mit_b2_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_segformer_mit_b2_rgb_pred_ndsm_ep100",
    },
    "ConvNeXt V2-Tiny (UPerNet)": {
        "rgb": "flair_convnextv2_tiny_rgb_llrd_ep100",
        "dsm": "flair_convnextv2_tiny_rgb_dsm_llrd_ep100",
        "gt_ndsm": "flair_convnextv2_tiny_rgb_ndsm_llrd_ep100",
        "gt_eval_pred": "flair_convnextv2_tiny_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_convnextv2_tiny_rgb_pred_ndsm_llrd_ep100",
    },
    "CMX (MiT-B2 Dual)": {
        "rgb": None,  # Dùng chung baseline Chỉ RGB của SegFormer (MiT-B2)
        "dsm": "flair_cmx_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "flair_cmx_mit_b2_rgb_ndsm_ep100",
        "gt_eval_pred": "flair_cmx_mit_b2_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_cmx_mit_b2_rgb_pred_ndsm_ep100",
    },
}

ARCH_SHORT: Dict[str, str] = {
    "U-Net / Dual-UNet (ResNet-34)": "UNet-R34",
    "SegFormer (MiT-B2)": "SegFormer-B2",
    "ConvNeXt V2-Tiny (UPerNet)": "ConvNeXtV2-T",
    "CMX (MiT-B2 Dual)": "CMX-B2",
}

INPUT_LABELS: List[Tuple[str, str]] = [
    ("rgb", "Chỉ RGB"),
    ("dsm", "RGB + DSM"),
    ("gt_ndsm", "RGB + GT nDSM"),
    ("gt_eval_pred", "Train GT → Test Pred"),
    ("pred_ndsm", "Train Pred → Test Pred"),
]

FLAIR_CLASS_NAMES: List[str] = [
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

FLAIR_CLASS_GROUPS: Dict[str, List[int]] = {
    "Height-4": [0, 9, 10, 11],
    "Ground-5": [1, 2, 3, 4, 5],
    "Agri-3": [6, 7, 8],
}


def _load_json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _fmt_num(val: Optional[float], digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}{suffix}"


def _fmt_delta(val: Optional[float], digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:+.{digits}f}{suffix}"


def _safe_diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), 2)


def _extract_class_iou_map(data: dict) -> Dict[int, dict]:
    return {int(c["class_id"]): c for c in data.get("per_class", [])}


def load_experiments(
    exp_root: Path,
    ckpt_filename: str,
    allow_missing: bool = False,
) -> Tuple[Dict[str, Dict[str, Optional[dict]]], Dict[str, Dict[str, Optional[dict]]]]:
    """Nạp toàn bộ JSON cho checkpoint chính và checkpoint phụ (best_building_iou)."""
    alt_filename = (
        "test_metrics_best_building_iou.json"
        if ckpt_filename == "test_metrics_best_miou12.json"
        else "test_metrics_best_miou12.json"
    )
    primary: Dict[str, Dict[str, Optional[dict]]] = {}
    secondary: Dict[str, Dict[str, Optional[dict]]] = {}
    missing: List[str] = []

    for arch, inp_map in FLAIR_MODEL_REGISTRY.items():
        primary[arch] = {}
        secondary[arch] = {}
        for inp_key, folder in inp_map.items():
            if folder is None:
                primary[arch][inp_key] = None
                secondary[arch][inp_key] = None
                continue
            p_path = exp_root / folder / ckpt_filename
            s_path = exp_root / folder / alt_filename
            p_data = _load_json(p_path)
            s_data = _load_json(s_path)
            if p_data is None:
                missing.append(str(p_path))
            primary[arch][inp_key] = p_data
            secondary[arch][inp_key] = s_data

    if missing and not allow_missing:
        print(f"[ERROR] Thiếu {len(missing)} file {ckpt_filename}:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        print("Truyền --allow_missing nếu muốn tiếp tục tổng hợp các cấu hình hiện có.", file=sys.stderr)
        sys.exit(1)

    return primary, secondary


def _get_rgb_ref(primary: Dict[str, Dict[str, Optional[dict]]], arch: str) -> Optional[dict]:
    """Lấy baseline Chỉ RGB tương ứng (CMX dùng chung SegFormer MiT-B2 RGB)."""
    if primary[arch].get("rgb") is not None:
        return primary[arch]["rgb"]
    if arch == "CMX (MiT-B2 Dual)":
        return primary["SegFormer (MiT-B2)"].get("rgb")
    return None


def build_flat_rows(
    primary: Dict[str, Dict[str, Optional[dict]]],
    secondary: Dict[str, Dict[str, Optional[dict]]],
) -> Tuple[List[dict], List[dict]]:
    main_rows: List[dict] = []
    per_class_rows: List[dict] = []

    for arch, inp_map in FLAIR_MODEL_REGISTRY.items():
        rgb_ref = _get_rgb_ref(primary, arch)
        dsm_ref = primary[arch].get("dsm")
        gt_ref = primary[arch].get("gt_ndsm")
        eval_pred_ref = primary[arch].get("gt_eval_pred")

        for inp_key, inp_label in INPUT_LABELS:
            d = primary[arch].get(inp_key)
            if d is None:
                continue
            d_alt = secondary[arch].get(inp_key)
            val_ref = d.get("val_reference") or {}
            per_dom = d.get("per_domain_test") or {}
            d012 = per_dom.get("D012-2019") or {}
            d083 = per_dom.get("D083-2020") or {}
            eff = d.get("efficiency") or {}

            miou12 = float(d["mIoU_12_classes"])
            mbiou12 = float(d["mBIoU_12_classes"])
            mf1_12 = float(d["mF1_12_classes"])
            oa = float(d["overall_accuracy"])
            miou_h = float(d["mIoU_height_classes"])
            miou_g = float(d["mIoU_ground_classes"])
            bld_iou = float(d["building_iou"])
            bld_biou = float(d["building_biou"])
            val_m12 = val_ref.get("val_mIoU_12_classes")
            val_gap = val_ref.get("val_test_miou12_gap")

            # Tính thêm nhóm Agri-3 (Agricultural, Plowed, Vineyard)
            pc_map = _extract_class_iou_map(d)
            agri_ious = [float(pc_map[cid]["iou"]) for cid in FLAIR_CLASS_GROUPS["Agri-3"] if cid in pc_map]
            miou_agri = round(sum(agri_ious) / len(agri_ious), 2) if agri_ious else None

            row = {
                "arch": arch,
                "arch_short": ARCH_SHORT[arch],
                "input_key": inp_key,
                "input_label": inp_label,
                "folder": inp_map[inp_key],
                "best_epoch": d.get("best_epoch"),
                "val_mIoU_12": val_m12,
                "test_mIoU_12": miou12,
                "val_test_gap": val_gap,
                "mIoU_height_4": miou_h,
                "mIoU_ground_5": miou_g,
                "mIoU_agri_3": miou_agri,
                "building_iou": bld_iou,
                "building_biou": bld_biou,
                "mBIoU_12": mbiou12,
                "mF1_12": mf1_12,
                "OA": oa,
                "delta_miou12_vs_rgb": _safe_diff(miou12, rgb_ref["mIoU_12_classes"]) if (rgb_ref and inp_key != "rgb") else None,
                "delta_height4_vs_rgb": _safe_diff(miou_h, rgb_ref["mIoU_height_classes"]) if (rgb_ref and inp_key != "rgb") else None,
                "delta_bld_vs_rgb": _safe_diff(bld_iou, rgb_ref["building_iou"]) if (rgb_ref and inp_key != "rgb") else None,
                "delta_miou12_vs_dsm": _safe_diff(miou12, dsm_ref["mIoU_12_classes"]) if (dsm_ref and inp_key in ("gt_ndsm", "gt_eval_pred", "pred_ndsm")) else None,
                "delta_bld_vs_dsm": _safe_diff(bld_iou, dsm_ref["building_iou"]) if (dsm_ref and inp_key in ("gt_ndsm", "gt_eval_pred", "pred_ndsm")) else None,
                "delta_miou12_vs_gt_ndsm": _safe_diff(miou12, gt_ref["mIoU_12_classes"]) if (gt_ref and inp_key in ("gt_eval_pred", "pred_ndsm")) else None,
                "delta_bld_vs_gt_ndsm": _safe_diff(bld_iou, gt_ref["building_iou"]) if (gt_ref and inp_key in ("gt_eval_pred", "pred_ndsm")) else None,
                "delta_pred_recovery": _safe_diff(miou12, eval_pred_ref["mIoU_12_classes"]) if (eval_pred_ref and inp_key == "pred_ndsm") else None,
                "D012_mIoU_12": d012.get("mIoU_12_classes"),
                "D012_height_4": d012.get("mIoU_height_classes"),
                "D012_bld_iou": d012.get("building_iou"),
                "D012_bld_biou": d012.get("building_biou"),
                "D083_mIoU_12": d083.get("mIoU_12_classes"),
                "D083_height_4": d083.get("mIoU_height_classes"),
                "D083_bld_iou": d083.get("building_iou"),
                "D083_bld_biou": d083.get("building_biou"),
                "alt_ckpt_best_epoch": d_alt.get("best_epoch") if d_alt else None,
                "alt_ckpt_test_mIoU_12": d_alt.get("mIoU_12_classes") if d_alt else None,
                "alt_ckpt_building_iou": d_alt.get("building_iou") if d_alt else None,
                "alt_ckpt_building_biou": d_alt.get("building_biou") if d_alt else None,
                "params_m": eff.get("total_params_m"),
                "train_vram_gb": round(float(eff["train_peak_vram_allocated_mb"]) / 1024.0, 2)
                if eff.get("train_peak_vram_allocated_mb")
                else None,
                "eval_vram_gb": round(float(eff["eval_peak_vram_allocated_mb"]) / 1024.0, 2)
                if eff.get("eval_peak_vram_allocated_mb")
                else None,
                "train_time_min": eff.get("total_train_time_min"),
                "train_time_hours": eff.get("total_train_time_hours"),
                "avg_epoch_sec": eff.get("avg_epoch_time_sec"),
                "time_to_best_hours": eff.get("time_to_best_epoch_hours"),
                "gpu_name": eff.get("gpu_name"),
            }
            main_rows.append(row)

            for cid in range(12):
                c = pc_map.get(cid)
                if c is None:
                    continue
                per_class_rows.append(
                    {
                        "arch": arch,
                        "arch_short": ARCH_SHORT[arch],
                        "input_key": inp_key,
                        "input_label": inp_label,
                        "class_id": cid,
                        "class_name": FLAIR_CLASS_NAMES[cid],
                        "iou": c.get("iou"),
                        "biou": c.get("biou"),
                        "f1": c.get("f1"),
                        "precision": c.get("precision"),
                        "recall": c.get("recall"),
                        "gt_pixels": c.get("gt_pixels"),
                    }
                )

    return main_rows, per_class_rows


def write_csv(rows: List[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def generate_markdown_report(
    main_rows: List[dict],
    primary: Dict[str, Dict[str, Optional[dict]]],
    ckpt_tag: str,
    pred_ndsm_report: Optional[dict] = None,
) -> str:
    lines: List[str] = []
    lines.append(f"# Báo Cáo Tổng Hợp Kết Quả Thực Nghiệm FLAIR-HUB (12 Lớp Chuẩn IGN — 19 Cấu Hình)")
    lines.append("")
    lines.append(f"- **Tập đánh giá:** Test Cross-Domain `1.231` mảnh `512 × 512` (`D012-2019`: 501 mảnh, `D083-2020`: 730 mảnh — 100% tỉnh mới chưa từng thấy khi train).")
    lines.append(f"- **Checkpoint chính thức:** `{ckpt_tag}` (Boundary IoU với độ dày dải biên `2 px = 40 cm` ở GSD `20 cm/px`).")
    lines.append(f"- **Ghi chú CMX:** CMX là kiến trúc song nhánh đa phương thức (`RGB + Elev`), dùng chung baseline `Chỉ RGB` của `SegFormer (MiT-B2)` cùng khung xương `nvidia/mit-b2`.")
    lines.append("")

    # --- BẢNG 1: TỔNG HỢP CHÍNH ---
    lines.append("## 1. Bảng Tổng Hợp Hiệu Năng Chính (4 Kiến Trúc × 5 Chế Độ Đầu Vào)")
    lines.append("")
    lines.append("| Kiến trúc | Đầu vào | Best Ep | Val mIoU-12 | **Test mIoU-12** | Val–Test Gap | **Height-4** | Ground-5 | Agri-3 | **Bld IoU** | **Bld BIoU** | mBIoU-12 | mF1-12 | OA |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    best_miou = max((r["test_mIoU_12"] for r in main_rows), default=-1.0)
    best_bld = max((r["building_iou"] for r in main_rows), default=-1.0)
    best_biou = max((r["building_biou"] for r in main_rows), default=-1.0)
    best_h4 = max((r["mIoU_height_4"] for r in main_rows), default=-1.0)

    for r in main_rows:
        m12_s = f"**{r['test_mIoU_12']:.2f}%**" if r["test_mIoU_12"] == best_miou else f"{r['test_mIoU_12']:.2f}%"
        h4_s = f"**{r['mIoU_height_4']:.2f}%**" if r["mIoU_height_4"] == best_h4 else f"{r['mIoU_height_4']:.2f}%"
        bi_s = f"**{r['building_iou']:.2f}%**" if r["building_iou"] == best_bld else f"{r['building_iou']:.2f}%"
        bb_s = f"**{r['building_biou']:.2f}%**" if r["building_biou"] == best_biou else f"{r['building_biou']:.2f}%"
        lines.append(
            f"| {r['arch_short']} | {r['input_label']} | {r['best_epoch']} | "
            f"{_fmt_num(r['val_mIoU_12'], 2, '%')} | {m12_s} | {_fmt_delta(r['val_test_gap'], 2, '%')} | "
            f"{h4_s} | {_fmt_num(r['mIoU_ground_5'], 2, '%')} | {_fmt_num(r['mIoU_agri_3'], 2, '%')} | "
            f"{bi_s} | {bb_s} | {_fmt_num(r['mBIoU_12'], 2, '%')} | {_fmt_num(r['mF1_12'], 2, '%')} | {_fmt_num(r['OA'], 2, '%')} |"
        )
    lines.append("")

    # --- BẢNG 2: PHÂN TÍCH MỨC TĂNG / GIẢM (DELTA) ---
    lines.append("## 2. Phân Tích Đóng Góp Độ Cao (DSM vs GT nDSM) & Tác Động Của Predicted nDSM (DSM2DTM)")
    lines.append("")
    lines.append("| Kiến trúc | Đầu vào | Test mIoU-12 | ΔmIoU vs RGB | ΔHeight-4 vs RGB | ΔBld vs RGB | ΔmIoU (vs DSM) | ΔBld (vs DSM) | ΔmIoU (vs GT nDSM) | Phục hồi (Pred→Pred vs GT→Pred) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in main_rows:
        if r["input_key"] == "rgb":
            continue
        lines.append(
            f"| {r['arch_short']} | {r['input_label']} | {r['test_mIoU_12']:.2f}% | "
            f"{_fmt_delta(r['delta_miou12_vs_rgb'], 2, '%')} | {_fmt_delta(r['delta_height4_vs_rgb'], 2, '%')} | "
            f"{_fmt_delta(r['delta_bld_vs_rgb'], 2, '%')} | {_fmt_delta(r['delta_miou12_vs_dsm'], 2, '%')} | "
            f"{_fmt_delta(r['delta_bld_vs_dsm'], 2, '%')} | {_fmt_delta(r['delta_miou12_vs_gt_ndsm'], 2, '%')} | "
            f"{_fmt_delta(r['delta_pred_recovery'], 2, '%')} |"
        )
    lines.append("")

    # --- BẢNG 3: PHÂN TÍCH CROSS-DOMAIN THEO TỈNH ---
    lines.append("## 3. Phân Tích Tổng Quát Hóa Cross-Domain Theo Tỉnh Test (`D012-2019` vs `D083-2020`)")
    lines.append("")
    lines.append("| Kiến trúc | Đầu vào | Val mIoU-12 | Test Chung | Val–Test Gap | D012 mIoU-12 | D012 Height-4 | D012 Bld IoU | D083 mIoU-12 | D083 Height-4 | D083 Bld IoU |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in main_rows:
        lines.append(
            f"| {r['arch_short']} | {r['input_label']} | {_fmt_num(r['val_mIoU_12'], 2, '%')} | "
            f"{r['test_mIoU_12']:.2f}% | {_fmt_delta(r['val_test_gap'], 2, '%')} | "
            f"{_fmt_num(r['D012_mIoU_12'], 2, '%')} | {_fmt_num(r['D012_height_4'], 2, '%')} | {_fmt_num(r['D012_bld_iou'], 2, '%')} | "
            f"{_fmt_num(r['D083_mIoU_12'], 2, '%')} | {_fmt_num(r['D083_height_4'], 2, '%')} | {_fmt_num(r['D083_bld_iou'], 2, '%')} |"
        )
    lines.append("")

    # --- BẢNG 4: CHI TIẾT 12 LỚP (IoU %) ---
    lines.append("## 4. Bảng Chi Tiết IoU (%) Theo Từng Lớp Trên 12 Lớp Chuẩn FLAIR-HUB")
    lines.append("")
    # Sắp cột theo 3 nhóm trực quan: Height-4 | Ground-5 | Agri-3
    ordered_cids = [0, 9, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8]
    hdr_cols = " | ".join(FLAIR_CLASS_NAMES[c] for c in ordered_cids)
    sep_cols = " | ".join([":---:"] * len(ordered_cids))
    lines.append(f"| Kiến trúc | Đầu vào | {hdr_cols} | mIoU-12 |")
    lines.append(f"| :--- | :--- | {sep_cols} | :---: |")
    for arch in FLAIR_MODEL_REGISTRY:
        for inp_key, inp_label in INPUT_LABELS:
            d = primary[arch].get(inp_key)
            if d is None:
                continue
            pc_map = _extract_class_iou_map(d)
            vals = " | ".join(f"{pc_map[c]['iou']:.2f}" if c in pc_map else "—" for c in ordered_cids)
            lines.append(f"| {ARCH_SHORT[arch]} | {inp_label} | {vals} | **{d['mIoU_12_classes']:.2f}** |")
    lines.append("")
    lines.append("*(Thứ tự cột nhóm: **Height-4** [Building, Deciduous, Coniferous, Brushwood] | **Ground-5** [Impervious, Pervious, Bare soil, Water, Herbaceous] | **Agri-3** [Agricultural, Plowed, Vineyard].)*")
    lines.append("")

    # --- BẢNG 5: SO SÁNH CHECKPOINT BEST_MIOU12 VS BEST_BUILDING_IOU ---
    lines.append("## 5. Đối Chiếu Checkpoint `best_miou12.pt` vs `best_building_iou.pt`")
    lines.append("")
    lines.append("| Kiến trúc | Đầu vào | Ep (Main) | Test mIoU-12 (Main) | Bld IoU (Main) | Ep (Alt) | Test mIoU-12 (Alt) | Bld IoU (Alt) | ΔmIoU-12 (Alt − Main) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in main_rows:
        d_alt_m = _safe_diff(r["alt_ckpt_test_mIoU_12"], r["test_mIoU_12"])
        lines.append(
            f"| {r['arch_short']} | {r['input_label']} | {r['best_epoch']} | {r['test_mIoU_12']:.2f}% | "
            f"{r['building_iou']:.2f}% | {r['alt_ckpt_best_epoch'] or '—'} | "
            f"{_fmt_num(r['alt_ckpt_test_mIoU_12'], 2, '%')} | {_fmt_num(r['alt_ckpt_building_iou'], 2, '%')} | "
            f"{_fmt_delta(d_alt_m, 2, '%')} |"
        )
    lines.append("")

    # --- BẢNG 6: HIỆU QUẢ TÍNH TOÁN ---
    lines.append("## 6. Đánh Đổi Độ Chính Xác vs Chi Phí Tính Toán (100 Epochs)")
    lines.append("")
    lines.append("| Kiến trúc | Đầu vào | Params (M) | Peak VRAM Train (GB) | Peak VRAM Infer (GB) | Tổng Train (phút) | Tổng Train (giờ) | TB / Epoch (s) | Tới Best Ep (giờ) | GPU |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
    for r in main_rows:
        if r["input_key"] == "gt_eval_pred":
            continue  # Eval-only dùng lại checkpoint của gt_ndsm
        lines.append(
            f"| {r['arch_short']} | {r['input_label']} | {_fmt_num(r['params_m'], 2)} | "
            f"{_fmt_num(r['train_vram_gb'], 2)} | {_fmt_num(r['eval_vram_gb'], 2)} | "
            f"{_fmt_num(r['train_time_min'], 1)} | {_fmt_num(r['train_time_hours'], 2)} | "
            f"{_fmt_num(r['avg_epoch_sec'], 1)} | {_fmt_num(r['time_to_best_hours'], 2)} | {r['gpu_name'] or '—'} |"
        )
    lines.append("")

    # --- BẢNG 7 (TÙY CHỌN): SAI SỐ THƯỢNG NGUỒN PRED nDSM TỪ DSM2DTM ---
    if pred_ndsm_report and pred_ndsm_report.get("splits"):
        lines.append("## 7. Chất Lượng Thượng Nguồn Của Predicted nDSM (DSM2DTM Zero-Shot vs GT nDSM IGN)")
        lines.append("")
        lines.append("| Split / Domain | Số mảnh | MAE (m) | RMSE (m) | Bias (m) | P95 Abs (m) | P99 Abs (m) | Pearson r |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for sp_name, sp_info in pred_ndsm_report["splits"].items():
            ov = sp_info.get("vs_gt_ndsm_overall") or {}
            if ov:
                lines.append(
                    f"| **{sp_name.upper()} (Tổng)** | {sp_info.get('converted_patches', '—')} | "
                    f"{_fmt_num(ov.get('mae_m'), 3)} | {_fmt_num(ov.get('rmse_m'), 3)} | "
                    f"{_fmt_delta(ov.get('bias_m'), 3)} | {_fmt_num(ov.get('p95_abs_m'), 3)} | "
                    f"{_fmt_num(ov.get('p99_abs_m'), 3)} | {_fmt_num(ov.get('pearson_r'), 4)} |"
                )
            for dom, dm in (sp_info.get("vs_gt_ndsm_by_domain") or {}).items():
                lines.append(
                    f"| &nbsp;&nbsp;↳ {sp_name}/{dom} | {dm.get('n_patches', '—')} | "
                    f"{_fmt_num(dm.get('mae_m'), 3)} | {_fmt_num(dm.get('rmse_m'), 3)} | "
                    f"{_fmt_delta(dm.get('bias_m'), 3)} | {_fmt_num(dm.get('p95_abs_m'), 3)} | "
                    f"{_fmt_num(dm.get('p99_abs_m'), 3)} | {_fmt_num(dm.get('pearson_r'), 4)} |"
                )
        lines.append("")

    return "\n".join(lines)


def print_console_summary(main_rows: List[dict]) -> None:
    print("\n" + "=" * 138)
    print("TỔNG HỢP NHANH 19 CẤU HÌNH FLAIR-HUB (TEST CROSS-DOMAIN: 1.231 MẢNH D012 & D083)")
    print("=" * 138)
    print(
        f"{'Kiến trúc':<14} | {'Đầu vào':<22} | {'Ep':>3} | {'Val12':>6} | {'Test12':>6} | "
        f"{'Gap':>6} | {'H-4':>6} | {'G-5':>6} | {'Bld':>6} | {'BIoU':>6} | "
        f"{'ΔRGB':>6} | {'ΔDSM':>6} | {'ΔGT':>6} | {'D012':>6} | {'D083':>6}"
    )
    print("-" * 138)
    for r in main_rows:
        print(
            f"{r['arch_short']:<14} | {r['input_label']:<22} | {str(r['best_epoch'] or '-'):>3} | "
            f"{_fmt_num(r['val_mIoU_12'], 2):>6} | {r['test_mIoU_12']:>6.2f} | "
            f"{_fmt_delta(r['val_test_gap'], 2):>6} | {r['mIoU_height_4']:>6.2f} | {r['mIoU_ground_5']:>6.2f} | "
            f"{r['building_iou']:>6.2f} | {r['building_biou']:>6.2f} | "
            f"{_fmt_delta(r['delta_miou12_vs_rgb'], 2):>6} | {_fmt_delta(r['delta_miou12_vs_dsm'], 2):>6} | "
            f"{_fmt_delta(r['delta_miou12_vs_gt_ndsm'], 2):>6} | "
            f"{_fmt_num(r['D012_mIoU_12'], 2):>6} | {_fmt_num(r['D083_mIoU_12'], 2):>6}"
        )
    print("=" * 138)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tổng hợp định lượng 19 cấu hình thực nghiệm FLAIR-HUB (Markdown, CSV, JSON)."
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
        help="Thư mục xuất báo cáo (mặc định: <exp_root>/flair_summary_all19)",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        choices=["best_miou12", "best_building_iou"],
        default="best_miou12",
        help="Checkpoint chính thức dùng để tổng hợp (mặc định: best_miou12)",
    )
    parser.add_argument(
        "--pred_ndsm_metrics",
        type=str,
        default=None,
        help="Tùy chọn: đường dẫn tới pred_ndsm_vs_gt_metrics.json để ghép Bảng 7",
    )
    parser.add_argument(
        "--allow_missing",
        action="store_true",
        help="Cho phép tổng hợp dù thiếu một số thư mục thực nghiệm",
    )
    args = parser.parse_args()

    exp_root = Path(args.exp_root)
    out_dir = Path(args.out_dir) if args.out_dir else (exp_root / "flair_summary_all19")
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_filename = f"test_metrics_{args.ckpt}.json"
    primary, secondary = load_experiments(exp_root, ckpt_filename, allow_missing=args.allow_missing)
    main_rows, per_class_rows = build_flat_rows(primary, secondary)

    pred_ndsm_report = _load_json(Path(args.pred_ndsm_metrics)) if args.pred_ndsm_metrics else None

    md_text = generate_markdown_report(main_rows, primary, args.ckpt, pred_ndsm_report)

    md_path = out_dir / "flair_summary_report.md"
    main_csv_path = out_dir / "flair_summary_main.csv"
    pc_csv_path = out_dir / "flair_summary_per_class.csv"
    json_path = out_dir / "flair_summary_all19.json"

    md_path.write_text(md_text, encoding="utf-8")
    write_csv(main_rows, main_csv_path)
    write_csv(per_class_rows, pc_csv_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "exp_root": str(exp_root),
                "checkpoint": args.ckpt,
                "num_experiments": len(main_rows),
                "main_table": main_rows,
                "per_class_table": per_class_rows,
                "pred_ndsm_upstream_metrics": pred_ndsm_report,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print_console_summary(main_rows)
    print(f"\n[DONE] Đã xuất báo cáo tổng hợp FLAIR-HUB ({len(main_rows)} cấu hình) tại: {out_dir}")
    print(f"  - Markdown : {md_path}")
    print(f"  - Main CSV : {main_csv_path}")
    print(f"  - 12-cls   : {pc_csv_path}")
    print(f"  - JSON     : {json_path}")


if __name__ == "__main__":
    main()
