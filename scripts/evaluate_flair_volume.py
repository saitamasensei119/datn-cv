"""
Script đánh giá & phân rã chi tiết sai số Thể tích 3D Tòa nhà (3D Building Volume Estimation)
trên tập Test Cross-Domain FLAIR-HUB (1.231 mảnh 512 x 512: D012-2019 & D083-2020,
GSD = 20 cm/px, ΔS = 0.04 m²/pixel, Building class_id = 0, ignore_index = 255).

Đồng bộ hoàn toàn phương pháp chẩn đoán với `scripts/evaluate_potsdam_volume.py`:
  1. Đánh giá đủ 4 tổ hợp trên toàn bộ 19 cấu hình (4 kiến trúc x 5 chế độ đầu vào):
       - Chuẩn đối chiếu (GT)         : GT Mask × GT nDSM
       - Chỉ sai số độ cao (DSM2DTM)  : GT Mask × Pred nDSM
       - Chỉ sai số phân đoạn (Mask)  : Pred Mask (19 cấu hình) × GT nDSM
       - End-to-End hoàn chỉnh        : Pred Mask (19 cấu hình) × Pred nDSM
  2. Phân rã 100% ngân sách sai số thể tích tuyệt đối cấp pixel (`E_abs`, không bù trừ):
       E_abs = V(FP_bnd2) + V(FP_far2) + V(FN_bnd2) + V(FN_int2) + Sum_TP(|H_pred - H_gt| * ΔS)
     trong đó:
       - Kiểm tra cả dải biên chuẩn BIoU FLAIR (`r = 2 px = 40 cm`) lẫn dải biên rộng (`r = 6 px = 1.2 m`)
       - Tách tiếp `FP` theo lớp GT gốc (Impervious / Pervious / Tree [Dec+Con+Bru] / Herbaceous / Other)
       - Phân tách theo 2 tỉnh Cross-Domain (`D012-2019` vs `D083-2020`).
  3. Chạy suy luận trực tiếp từ `checkpoints/best_miou12.pt` trên GPU (FP16, BS=16, ~15s/model)
     và tự động dùng lại `class_id_masks` nếu đã lưu sẵn.
  4. Xuất báo cáo Markdown + CSV + JSON + 2 biểu đồ chẩn đoán 300 DPI.

Cách chạy trên Server:
    python3 scripts/evaluate_flair_volume.py \
      --exp_root /home/work2/datct/experiments \
      --data_root data/flair_hub_512 \
      --pred_ndsm_dir data/flair_hub_512_pred_ndsm \
      --out_dir /home/work2/datct/experiments/flair_volume_analysis
"""

import argparse
import csv
import gc
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Khớp 100% với flair_experiments_list.txt & summarize_flair_results.py
FLAIR_MODEL_REGISTRY: Dict[str, Dict[str, Optional[str]]] = {
    "UNet-R34": {
        "rgb": "flair_unet_r34_rgb_ep100",
        "dsm": "flair_unet_r34_rgb_dsm_ep100",
        "gt_ndsm": "flair_unet_r34_rgb_ndsm_ep100",
        "gt_eval_pred": "flair_unet_r34_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_unet_r34_rgb_pred_ndsm_ep100",
    },
    "SegFormer-B2": {
        "rgb": "flair_segformer_mit_b2_rgb_ep100",
        "dsm": "flair_segformer_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "flair_segformer_mit_b2_rgb_ndsm_ep100",
        "gt_eval_pred": "flair_segformer_mit_b2_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_segformer_mit_b2_rgb_pred_ndsm_ep100",
    },
    "ConvNeXtV2-T": {
        "rgb": "flair_convnextv2_tiny_rgb_llrd_ep100",
        "dsm": "flair_convnextv2_tiny_rgb_dsm_llrd_ep100",
        "gt_ndsm": "flair_convnextv2_tiny_rgb_ndsm_llrd_ep100",
        "gt_eval_pred": "flair_convnextv2_tiny_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_convnextv2_tiny_rgb_pred_ndsm_llrd_ep100",
    },
    "CMX-B2": {
        "rgb": None,
        "dsm": "flair_cmx_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "flair_cmx_mit_b2_rgb_ndsm_ep100",
        "gt_eval_pred": "flair_cmx_mit_b2_rgb_pred_ndsm_eval",
        "pred_ndsm": "flair_cmx_mit_b2_rgb_pred_ndsm_ep100",
    },
}

INPUT_LABELS: Dict[str, str] = {
    "rgb": "Chỉ RGB",
    "dsm": "RGB + DSM",
    "gt_ndsm": "RGB + GT nDSM",
    "gt_eval_pred": "Train GT → Test Pred",
    "pred_ndsm": "Train Pred → Test Pred",
}

# Bitmask nén 4 mặt nạ biên vào 1 byte uint8 để tiết kiệm RAM
BIT_IN2 = 1 << 0
BIT_OUT2 = 1 << 1
BIT_IN6 = 1 << 2
BIT_OUT6 = 1 << 3


def _binary_morph_square(mask_bool: np.ndarray, radius: int, mode: str) -> np.ndarray:
    h, w = mask_bool.shape
    k = 2 * radius + 1
    if mode == "erode":
        pad = np.pad(mask_bool, ((radius, radius), (radius, radius)), mode="edge")
        vert = np.ones((h, w + 2 * radius), dtype=bool)
        for dy in range(k):
            vert &= pad[dy : dy + h, :]
        out = np.ones((h, w), dtype=bool)
        for dx in range(k):
            out &= vert[:, dx : dx + w]
        return out
    else:
        pad = np.pad(mask_bool, ((radius, radius), (radius, radius)), mode="constant", constant_values=False)
        vert = np.zeros((h, w + 2 * radius), dtype=bool)
        for dy in range(k):
            vert |= pad[dy : dy + h, :]
        out = np.zeros((h, w), dtype=bool)
        for dx in range(k):
            out |= vert[:, dx : dx + w]
        return out


def compute_packed_boundary_bits(gt_bld: np.ndarray, r_small: int = 2, r_wide: int = 6) -> np.ndarray:
    """Đóng gói 4 dải biên (inner/outer ở r_small và r_wide) vào 1 mảng uint8."""
    bits = np.zeros(gt_bld.shape, dtype=np.uint8)
    if not np.any(gt_bld):
        return bits
    er_s = _binary_morph_square(gt_bld, radius=r_small, mode="erode")
    di_s = _binary_morph_square(gt_bld, radius=r_small, mode="dilate")
    er_w = _binary_morph_square(gt_bld, radius=r_wide, mode="erode")
    di_w = _binary_morph_square(gt_bld, radius=r_wide, mode="dilate")

    bits[gt_bld & (~er_s)] |= BIT_IN2
    bits[di_s & (~gt_bld)] |= BIT_OUT2
    bits[gt_bld & (~er_w)] |= BIT_IN6
    bits[di_w & (~gt_bld)] |= BIT_OUT6
    return bits


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def evaluate_patch_volume(
    gt_mask: np.ndarray,
    gt_ndsm: np.ndarray,
    pred_bld: np.ndarray,
    eval_ndsm: np.ndarray,
    bnd_bits: np.ndarray,
    pixel_area: float,
) -> dict:
    """
    Tính chỉ số thể tích & phân rã 5 thành phần cho 1 mảnh FLAIR-HUB (512x512).
    Building class_id = 0, ignore_index = 255.
    """
    valid = (gt_mask != 255) & (gt_mask < 12)
    g_b = (gt_mask == 0) & valid
    p_b = pred_bld & valid

    tp = g_b & p_b
    fp = (~g_b) & p_b
    fn = g_b & (~p_b)

    v_gt = float(np.sum(gt_ndsm[g_b], dtype=np.float64) * pixel_area)
    v_pred = float(np.sum(eval_ndsm[p_b], dtype=np.float64) * pixel_area)

    out2 = (bnd_bits & BIT_OUT2) != 0
    in2 = (bnd_bits & BIT_IN2) != 0
    out6 = (bnd_bits & BIT_OUT6) != 0
    in6 = (bnd_bits & BIT_IN6) != 0

    v_fp_bnd2 = float(np.sum(eval_ndsm[fp & out2], dtype=np.float64) * pixel_area)
    v_fp_far2 = float(np.sum(eval_ndsm[fp & (~out2)], dtype=np.float64) * pixel_area)
    v_fn_bnd2 = float(np.sum(gt_ndsm[fn & in2], dtype=np.float64) * pixel_area)
    v_fn_int2 = float(np.sum(gt_ndsm[fn & (~in2)], dtype=np.float64) * pixel_area)

    v_fp_bnd6 = float(np.sum(eval_ndsm[fp & out6], dtype=np.float64) * pixel_area)
    v_fn_bnd6 = float(np.sum(gt_ndsm[fn & in6], dtype=np.float64) * pixel_area)

    diff_tp = eval_ndsm[tp].astype(np.float64) - gt_ndsm[tp].astype(np.float64)
    v_h_tp_signed = float(np.sum(diff_tp) * pixel_area)
    v_h_tp_abs = float(np.sum(np.abs(diff_tp)) * pixel_area)

    # Phân rã FP theo nhóm lớp GT gốc (FLAIR-12)
    fp_imp = float(np.sum(eval_ndsm[fp & (gt_mask == 1)], dtype=np.float64) * pixel_area)
    fp_perv = float(np.sum(eval_ndsm[fp & (gt_mask == 2)], dtype=np.float64) * pixel_area)
    fp_tree = float(np.sum(eval_ndsm[fp & ((gt_mask == 9) | (gt_mask == 10) | (gt_mask == 11))], dtype=np.float64) * pixel_area)
    fp_herb = float(np.sum(eval_ndsm[fp & (gt_mask == 5)], dtype=np.float64) * pixel_area)
    fp_other = float(np.sum(eval_ndsm[fp & ((gt_mask == 3) | (gt_mask == 4) | (gt_mask == 6) | (gt_mask == 7) | (gt_mask == 8))], dtype=np.float64) * pixel_area)

    e_abs = v_fp_bnd2 + v_fp_far2 + v_fn_bnd2 + v_fn_int2 + v_h_tp_abs

    return {
        "v_gt_m3": v_gt,
        "v_pred_m3": v_pred,
        "v_net_err_m3": v_pred - v_gt,
        "e_abs_total_m3": e_abs,
        "v_fp_bnd2_m3": v_fp_bnd2,
        "v_fp_far2_m3": v_fp_far2,
        "v_fn_bnd2_m3": v_fn_bnd2,
        "v_fn_int2_m3": v_fn_int2,
        "v_fp_bnd6_m3": v_fp_bnd6,
        "v_fn_bnd6_m3": v_fn_bnd6,
        "v_h_tp_signed_m3": v_h_tp_signed,
        "v_h_tp_abs_m3": v_h_tp_abs,
        "fp_imp_m3": fp_imp,
        "fp_perv_m3": fp_perv,
        "fp_tree_m3": fp_tree,
        "fp_herb_m3": fp_herb,
        "fp_other_m3": fp_other,
        "tp_px": int(np.count_nonzero(tp)),
        "fp_px": int(np.count_nonzero(fp)),
        "fn_px": int(np.count_nonzero(fn)),
    }


def aggregate_patch_stats(
    meta: dict,
    patch_records: List[dict],
    min_patch_vol_m3: float = 100.0,
) -> dict:
    v_gt = np.array([p["v_gt_m3"] for p in patch_records], dtype=np.float64)
    v_pr = np.array([p["v_pred_m3"] for p in patch_records], dtype=np.float64)
    tot_gt = float(np.sum(v_gt))
    tot_pr = float(np.sum(v_pr))

    sum_keys = [
        "e_abs_total_m3",
        "v_fp_bnd2_m3", "v_fp_far2_m3", "v_fn_bnd2_m3", "v_fn_int2_m3",
        "v_fp_bnd6_m3", "v_fn_bnd6_m3",
        "v_h_tp_signed_m3", "v_h_tp_abs_m3",
        "fp_imp_m3", "fp_perv_m3", "fp_tree_m3", "fp_herb_m3", "fp_other_m3",
    ]
    sums = {k: float(sum(p[k] for p in patch_records)) for k in sum_keys}
    e_abs = max(sums["e_abs_total_m3"], 1e-9)
    tot_fp = max(sums["v_fp_bnd2_m3"] + sums["v_fp_far2_m3"], 1e-9)

    tp_tot = sum(p["tp_px"] for p in patch_records)
    fp_tot = sum(p["fp_px"] for p in patch_records)
    fn_tot = sum(p["fn_px"] for p in patch_records)
    bld_iou = tp_tot / max(tp_tot + fp_tot + fn_tot, 1) * 100.0

    # Patch MAPE & Median APE chỉ tính trên các mảnh có công trình đáng kể (>= min_patch_vol_m3)
    nz_mask = v_gt >= min_patch_vol_m3
    if np.any(nz_mask):
        apes = np.abs(v_pr[nz_mask] - v_gt[nz_mask]) / v_gt[nz_mask] * 100.0
        patch_mape = float(np.mean(apes))
        patch_med_ape = float(np.median(apes))
        n_bld_patches = int(np.sum(nz_mask))
    else:
        patch_mape = patch_med_ape = 0.0
        n_bld_patches = 0

    # Phân tách theo 2 tỉnh Test Cross-Domain (D012-2019 & D083-2020)
    dom_stats = {}
    for dom in ("D012-2019", "D083-2020"):
        sub = [p for p in patch_records if p.get("domain") == dom]
        if not sub:
            continue
        dg = float(sum(p["v_gt_m3"] for p in sub))
        dp = float(sum(p["v_pred_m3"] for p in sub))
        de = float(sum(p["e_abs_total_m3"] for p in sub))
        dom_stats[f"{dom[:4]}_rve_pct"] = round(abs(dp - dg) / max(dg, 1e-6) * 100.0, 2)
        dom_stats[f"{dom[:4]}_bias_pct"] = round((dp - dg) / max(dg, 1e-6) * 100.0, 2)
        dom_stats[f"{dom[:4]}_e_abs_pct"] = round(de / max(dg, 1e-6) * 100.0, 2)

    return {
        **meta,
        "num_patches": len(patch_records),
        "num_bld_patches": n_bld_patches,
        "building_iou_pct": round(bld_iou, 2),
        "total_v_gt_m3": round(tot_gt, 1),
        "total_v_pred_m3": round(tot_pr, 1),
        "global_rve_pct": round(abs(tot_pr - tot_gt) / max(tot_gt, 1e-6) * 100.0, 2),
        "global_bias_pct": round((tot_pr - tot_gt) / max(tot_gt, 1e-6) * 100.0, 2),
        "patch_mape_pct": round(patch_mape, 2),
        "patch_median_ape_pct": round(patch_med_ape, 2),
        "patch_rmse_m3": round(float(np.sqrt(np.mean((v_pr - v_gt) ** 2))), 1),
        "patch_r2": round(r2_score_np(v_gt, v_pr), 4),
        "pixel_abs_vol_err_m3": round(sums["e_abs_total_m3"], 1),
        "pixel_abs_vol_err_pct_of_gt": round(sums["e_abs_total_m3"] / max(tot_gt, 1e-6) * 100.0, 2),
        "share_fp_bnd2_pct": round(sums["v_fp_bnd2_m3"] / e_abs * 100.0, 2),
        "share_fp_far2_pct": round(sums["v_fp_far2_m3"] / e_abs * 100.0, 2),
        "share_fn_bnd2_pct": round(sums["v_fn_bnd2_m3"] / e_abs * 100.0, 2),
        "share_fn_int2_pct": round(sums["v_fn_int2_m3"] / e_abs * 100.0, 2),
        "share_boundary2_total_pct": round((sums["v_fp_bnd2_m3"] + sums["v_fn_bnd2_m3"]) / e_abs * 100.0, 2),
        "share_non_boundary2_total_pct": round((sums["v_fp_far2_m3"] + sums["v_fn_int2_m3"]) / e_abs * 100.0, 2),
        "share_boundary6_total_pct": round((sums["v_fp_bnd6_m3"] + sums["v_fn_bnd6_m3"]) / e_abs * 100.0, 2),
        "share_height_tp_pct": round(sums["v_h_tp_abs_m3"] / e_abs * 100.0, 2),
        "fp_from_Impervious_pct": round(sums["fp_imp_m3"] / tot_fp * 100.0, 1),
        "fp_from_Pervious_pct": round(sums["fp_perv_m3"] / tot_fp * 100.0, 1),
        "fp_from_Tree_pct": round(sums["fp_tree_m3"] / tot_fp * 100.0, 1),
        "fp_from_Herbaceous_pct": round(sums["fp_herb_m3"] / tot_fp * 100.0, 1),
        "fp_from_Other_pct": round(sums["fp_other_m3"] / tot_fp * 100.0, 1),
        **dom_stats,
    }


def _find_saved_mask_dir(exp_dir: Path, expected_count: int) -> Optional[Path]:
    for cand in exp_dir.glob("Mask_FLAIR_*_Outputs/class_id_masks"):
        if cand.is_dir() and len(list(cand.glob("*_mask_id.png"))) >= expected_count:
            return cand
    return None


def _build_flair_model_and_loader(
    arch: str,
    inp_key: str,
    data_root: Path,
    pred_ndsm_dir: Optional[Path],
    batch_size: int,
    num_workers: int,
):
    import torch
    from torch.utils.data import DataLoader
    from src.dataset_flair_hub import FlairHubDataset

    if inp_key == "rgb":
        modality = "rgb"
        override_dir = None
    elif inp_key == "dsm":
        modality = "rgb_dsm"
        override_dir = None
    elif inp_key == "gt_ndsm":
        modality = "rgb_ndsm"
        override_dir = None
    else:
        modality = "rgb_ndsm"
        override_dir = pred_ndsm_dir

    if arch == "UNet-R34":
        elev_ch = 3
        if inp_key == "rgb":
            from src.model_unet_resnet34_rgb import UNetResNet34RGBBaseline

            model = UNetResNet34RGBBaseline(num_classes=12, in_channels=3, pretrained=False, ignore_index=255)
        else:
            from src.model_unet_resnet34_rgb_dsm import DualUNetResNet34RGBDSM

            model = DualUNetResNet34RGBDSM(num_classes=12, rgb_in_channels=3, dsm_in_channels=3, pretrained=False, ignore_index=255)
    elif arch == "SegFormer-B2":
        elev_ch = 1
        if inp_key == "rgb":
            from src.model_flair_segformer import FlairSegFormerRGB

            model = FlairSegFormerRGB(num_classes=12, ignore_index=255, pretrained=False)
        else:
            from src.model_flair_segformer import FlairSegFormerEarlyFusion4Ch

            model = FlairSegFormerEarlyFusion4Ch(num_classes=12, ignore_index=255, pretrained=False)
    elif arch == "ConvNeXtV2-T":
        elev_ch = 1
        from src.model_flair_convnextv2 import FlairConvNeXtV2TinyUPerNet

        model = FlairConvNeXtV2TinyUPerNet(
            in_channels=3 if inp_key == "rgb" else 4,
            num_classes=12,
            ignore_index=255,
            pretrained=False,
        )
    elif arch == "CMX-B2":
        elev_ch = 3
        from src.model_flair_cmx import FlairCMXMiTB2

        model = FlairCMXMiTB2(num_classes=12, dsm_in_channels=3, ignore_index=255, pretrained=False)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    test_ds = FlairHubDataset(
        root_dir=data_root,
        split="test",
        modality=modality,
        is_train=False,
        elev_channels=elev_ch,
        ndsm_1ch_mode="linear",
        override_ndsm_dir=override_dir,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return model, test_loader, modality


def generate_markdown_report(summaries: List[dict], has_pred_ndsm: bool) -> str:
    lines: List[str] = []
    lines.append("# Báo Cáo Đánh Giá & Phân Rã Sai Số Thể Tích 3D Tòa Nhà (FLAIR-HUB Cross-Domain — 1.231 Mảnh Test)")
    lines.append("")
    lines.append("- **Công thức tích phân:** $V_{\\text{Building}} = \\sum_{(y,x)\\in \\widehat{\\Omega}_{\\text{Bld}}} H_{\\text{nDSM}}(y,x)\\cdot \\Delta S$, với $\\Delta S = 0.20 \\times 0.20 = 0.04\\text{ m}^2/\\text{px}$ (`Building class_id = 0`).")
    lines.append("- **Ý nghĩa `E_abs (%)`:** Tổng sai số thể tích tuyệt đối cấp pixel *không bù trừ âm/dương* chia cho $V_{\\text{GT}}$.")
    lines.append("- **Dải biên kiểm tra:** `r = 2 px` (`40 cm` — chuẩn BIoU FLAIR) và `r = 6 px` (`1.2 m` — dải biên rộng). `Patch MAPE` tính trên các mảnh có $V_{\\text{GT}} \\ge 100\\text{ m}^3$.")
    lines.append("")

    gt_rows = [s for s in summaries if s["height_source"] == "GT_nDSM"]
    pr_rows = [s for s in summaries if s["height_source"] == "Pred_nDSM"]

    lines.append("## 1. Tác Động Của Riêng Mô Hình Phân Đoạn (`Pred Mask × GT nDSM` — Loại Trừ Sai Số Chiều Cao)")
    lines.append("")
    lines.append("| Kiến trúc | Đầu vào Mask | Bld IoU | Global RVE | Bias (%) | Patch MAPE | Med APE | Patch $R^2$ | **E_abs / GT** | **Biên 2px (%)** | **Biên 6px (%)** | **Ngoài biên (%)** | D012 E_abs | D083 E_abs |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in gt_rows:
        lines.append(
            f"| {r['arch']} | {r['input_label']} | {r['building_iou_pct']:.2f}% | "
            f"**{r['global_rve_pct']:.2f}%** | {r['global_bias_pct']:+.2f}% | {r['patch_mape_pct']:.2f}% | "
            f"{r['patch_median_ape_pct']:.2f}% | {r['patch_r2']:.4f} | **{r['pixel_abs_vol_err_pct_of_gt']:.2f}%** | "
            f"{r['share_boundary2_total_pct']:.1f}% | {r['share_boundary6_total_pct']:.1f}% | "
            f"**{r['share_non_boundary2_total_pct']:.1f}%** | {r.get('D012_e_abs_pct', '—')}% | {r.get('D083_e_abs_pct', '—')}% |"
        )
    lines.append("")

    if has_pred_ndsm and pr_rows:
        lines.append("## 2. Pipeline Thực Tế End-to-End (`Mask × Pred nDSM [DSM2DTM Zero-Shot]`) — Stress-Test Khi Độ Cao Thượng Nguồn Xấu")
        lines.append("")
        lines.append("| Kiến trúc | Đầu vào Mask | Bld IoU | Global RVE | Bias (%) | Patch MAPE | Med APE | Patch $R^2$ | **E_abs / GT** | **Biên 2px (%)** | **Ngoài biên (%)** | **Height-TP (%)** | D012 Bias | D083 Bias |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in pr_rows:
            lines.append(
                f"| {r['arch']} | {r['input_label']} | {r['building_iou_pct']:.2f}% | "
                f"**{r['global_rve_pct']:.2f}%** | {r['global_bias_pct']:+.2f}% | {r['patch_mape_pct']:.2f}% | "
                f"{r['patch_median_ape_pct']:.2f}% | {r['patch_r2']:.4f} | **{r['pixel_abs_vol_err_pct_of_gt']:.2f}%** | "
                f"{r['share_boundary2_total_pct']:.1f}% | {r['share_non_boundary2_total_pct']:.1f}% | "
                f"**{r['share_height_tp_pct']:.1f}%** | {r.get('D012_bias_pct', 0.0):+.2f}% | {r.get('D083_bias_pct', 0.0):+.2f}% |"
            )
        lines.append("")

    lines.append("## 3. Chẩn Đoán Chi Tiết Nguồn Sai Số (Biên vs Lõi vs Lớp GT Gây Rò Rỉ Thể Tích FP)")
    lines.append("")
    lines.append("| Nguồn độ cao | Kiến trúc | Đầu vào | FP Biên 2px (%) | FP Xa biên (%) | FN Biên 2px (%) | FN Lõi (%) | Height TP (%) | FP `Imp` | FP `Perv` | FP `Tree(3)` | FP `Herb` | FP `Other` |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in summaries:
        if r["arch"] == "GT_Mask (Oracle)":
            continue
        lines.append(
            f"| {r['height_source']} | {r['arch']} | {r['input_label']} | "
            f"{r['share_fp_bnd2_pct']:.1f}% | {r['share_fp_far2_pct']:.1f}% | "
            f"{r['share_fn_bnd2_pct']:.1f}% | {r['share_fn_int2_pct']:.1f}% | "
            f"{r['share_height_tp_pct']:.1f}% | "
            f"**{r['fp_from_Impervious_pct']:.1f}%** | {r['fp_from_Pervious_pct']:.1f}% | "
            f"**{r['fp_from_Tree_pct']:.1f}%** | {r['fp_from_Herbaceous_pct']:.1f}% | {r['fp_from_Other_pct']:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def plot_flair_volume_charts(summaries: List[dict], out_dir: Path) -> None:
    if plt is None:
        return

    for tag, src_key, title_suffix in [
        ("gt_ndsm", "GT_nDSM", "Riêng Phân đoạn (Pred Mask × GT nDSM)"),
        ("pred_ndsm", "Pred_nDSM", "End-to-End (Pred Mask × Pred nDSM [DSM2DTM Zero-Shot])"),
    ]:
        rows = [r for r in summaries if r["height_source"] == src_key and r["arch"] != "GT_Mask (Oracle)"]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(13.5, max(5.8, 0.42 * len(rows) + 1.8)))
        labels = [f"{r['arch']} | {r['input_label']}" for r in rows]
        y = np.arange(len(labels))
        parts = [
            ("Biên FP (2px)", [r["share_fp_bnd2_pct"] for r in rows], "#e67e22"),
            ("Xa biên FP", [r["share_fp_far2_pct"] for r in rows], "#c0392b"),
            ("Biên FN (2px)", [r["share_fn_bnd2_pct"] for r in rows], "#5dade2"),
            ("Lõi FN (Bỏ sót mái)", [r["share_fn_int2_pct"] for r in rows], "#1f618d"),
            ("Sai số độ cao TP (DSM2DTM)", [r["share_height_tp_pct"] for r in rows], "#27ae60"),
        ]
        left = np.zeros(len(rows))
        for name, vals, col in parts:
            v_arr = np.array(vals, dtype=np.float64)
            if np.max(v_arr) < 0.05:
                continue
            ax.barh(y, v_arr, left=left, color=col, edgecolor="white", linewidth=0.5, label=name)
            for idx, (lv, vv) in enumerate(zip(left, v_arr)):
                if vv >= 6.5:
                    ax.text(lv + vv / 2.0, idx, f"{vv:.1f}%", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
            left += v_arr

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Tỷ trọng trong tổng sai số thể tích tuyệt đối cấp pixel E_abs (%)", fontsize=10.2, fontweight="bold")
        ax.set_title(f"Phân rã 100% sai số Thể tích 3D — FLAIR-HUB Cross-Domain | {title_suffix}", fontsize=12.0, fontweight="bold", pad=12)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.8, frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p = out_dir / f"flair_vol_decomposition_{tag}.png"
        plt.savefig(p, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Biểu đồ -> {p}")


def write_csv(rows: List[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đánh giá & phân rã sai số Thể tích 3D Tòa nhà trên 1.231 mảnh Test FLAIR-HUB."
    )
    parser.add_argument("--exp_root", type=str, default="/home/work2/datct/experiments")
    parser.add_argument("--data_root", type=str, default="data/flair_hub_512")
    parser.add_argument("--pred_ndsm_dir", type=str, default="data/flair_hub_512_pred_ndsm")
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--ckpt", type=str, choices=["best_miou12", "best_building_iou"], default="best_miou12")
    parser.add_argument("--gsd", type=float, default=0.20, help="FLAIR-HUB GSD = 0.20 m/px")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--min_patch_vol_m3", type=float, default=100.0, help="Ngưỡng thể tích GT tối thiểu để tính Patch MAPE")
    args = parser.parse_args()

    import torch
    from tqdm.auto import tqdm

    exp_root = Path(args.exp_root)
    data_root = Path(args.data_root)
    pred_ndsm_root = Path(args.pred_ndsm_dir) if args.pred_ndsm_dir else None
    out_dir = Path(args.out_dir) if args.out_dir else (exp_root / "flair_volume_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pixel_area = args.gsd * args.gsd

    # 1. Nạp trước toàn bộ GT Mask + GT nDSM + Pred nDSM + Boundary Bitmask của 1.231 mảnh Test vào RAM (~3 GB)
    gt_mask_dir = data_root / "test" / "masks"
    gt_ndsm_dir = data_root / "test" / "ndsm"
    pred_ndsm_test_dir = None
    if pred_ndsm_root is not None:
        cand = pred_ndsm_root / "test" / "ndsm"
        pred_ndsm_test_dir = cand if cand.is_dir() else (pred_ndsm_root if pred_ndsm_root.is_dir() else None)

    stems = [p.stem for p in sorted(gt_mask_dir.glob("*.png"))]
    if not stems:
        raise FileNotFoundError(f"Không tìm thấy mảnh GT Mask trong {gt_mask_dir}")

    print(f"[PRELOAD] Đang nạp {len(stems)} mảnh Test FLAIR-HUB (GT Mask, GT nDSM, Pred nDSM & Boundary bands)...")
    gt_masks: Dict[str, np.ndarray] = {}
    gt_ndsms: Dict[str, np.ndarray] = {}
    pred_ndsms: Dict[str, np.ndarray] = {}
    bnd_bits_map: Dict[str, np.ndarray] = {}
    domains_map: Dict[str, str] = {}

    for stem in tqdm(stems, desc="Preload FLAIR Test"):
        gm = np.array(Image.open(gt_mask_dir / f"{stem}.png").convert("L"), dtype=np.uint8)
        gn = np.maximum(np.load(gt_ndsm_dir / f"{stem}.npy").astype(np.float32), 0.0)
        gt_masks[stem] = gm
        gt_ndsms[stem] = gn
        bnd_bits_map[stem] = compute_packed_boundary_bits((gm == 0), r_small=2, r_wide=6)
        domains_map[stem] = stem.split("_")[0]

        if pred_ndsm_test_dir is not None:
            pp = pred_ndsm_test_dir / f"{stem}.npy"
            if pp.is_file():
                pn = np.maximum(np.load(pp).astype(np.float32), 0.0)
                pred_ndsms[stem] = pn

    has_pred_ndsm = len(pred_ndsms) == len(stems)
    print(f"[PRELOAD OK] {len(stems)} mảnh | Pred nDSM: {'ĐỦ 100%' if has_pred_ndsm else f'{len(pred_ndsms)}/{len(stems)}'}")

    summaries: List[dict] = []

    # 2. Oracle Height-only: GT Mask × Pred nDSM
    if has_pred_ndsm:
        ora_recs = []
        for stem in stems:
            gm = gt_masks[stem]
            rec = evaluate_patch_volume(gm, gt_ndsms[stem], (gm == 0), pred_ndsms[stem], bnd_bits_map[stem], pixel_area)
            rec["domain"] = domains_map[stem]
            ora_recs.append(rec)
        ora_meta = {
            "height_source": "Pred_nDSM",
            "arch": "GT_Mask (Oracle)",
            "input_key": "oracle",
            "input_label": "GT Mask (Chỉ sai số DSM2DTM)",
        }
        summaries.append(aggregate_patch_stats(ora_meta, ora_recs, min_patch_vol_m3=args.min_patch_vol_m3))

    # 3. Chạy lần lượt 19 cấu hình (mỗi model chỉ forward 1 pass -> đánh giá đồng thời GT nDSM & Pred nDSM!)
    for arch, inp_map in FLAIR_MODEL_REGISTRY.items():
        for inp_key, folder in inp_map.items():
            if folder is None:
                continue
            exp_dir = exp_root / folder
            ckpt_path = exp_dir / "checkpoints" / f"{args.ckpt}.pt"
            saved_mask_dir = _find_saved_mask_dir(exp_dir, len(stems))

            if saved_mask_dir is None and not ckpt_path.is_file():
                print(f"[SKIP] Không thấy checkpoint {ckpt_path} cho {arch} | {inp_key}")
                continue

            gt_recs: List[dict] = []
            pr_recs: List[dict] = []

            if saved_mask_dir is not None:
                print(f"[EVAL-DISK] {arch:<13} | {INPUT_LABELS[inp_key]:<22} (đọc mask lưu sẵn)")
                for stem in stems:
                    pm = np.array(Image.open(saved_mask_dir / f"{stem}_mask_id.png").convert("L"), dtype=np.uint8)
                    pred_bld = (pm == 0)
                    r_g = evaluate_patch_volume(gt_masks[stem], gt_ndsms[stem], pred_bld, gt_ndsms[stem], bnd_bits_map[stem], pixel_area)
                    r_g["domain"] = domains_map[stem]
                    gt_recs.append(r_g)
                    if has_pred_ndsm:
                        r_p = evaluate_patch_volume(gt_masks[stem], gt_ndsms[stem], pred_bld, pred_ndsms[stem], bnd_bits_map[stem], pixel_area)
                        r_p["domain"] = domains_map[stem]
                        pr_recs.append(r_p)
            else:
                model, test_loader, modality = _build_flair_model_and_loader(
                    arch=arch,
                    inp_key=inp_key,
                    data_root=data_root,
                    pred_ndsm_dir=pred_ndsm_root,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                )
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
                del ckpt
                model = model.to(device).eval()

                with torch.no_grad():
                    for batch in tqdm(test_loader, desc=f"{arch} | {INPUT_LABELS[inp_key]}", leave=False):
                        imgs = batch["pixel_values"].to(device, non_blocking=True)
                        names = batch["name"]
                        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=torch.float16):
                            if modality == "rgb":
                                out = model(imgs)
                            elif modality == "rgb_dsm":
                                dsms = batch["dsm_values"].to(device, non_blocking=True)
                                out = model(imgs, dsms)
                            else:
                                ndsms = batch["ndsm_values"].to(device, non_blocking=True)
                                out = model(imgs, ndsms)
                            preds = out["mask_rgb"].cpu().numpy()

                        for i, stem in enumerate(names):
                            pred_bld = (preds[i] == 0)
                            r_g = evaluate_patch_volume(gt_masks[stem], gt_ndsms[stem], pred_bld, gt_ndsms[stem], bnd_bits_map[stem], pixel_area)
                            r_g["domain"] = domains_map[stem]
                            gt_recs.append(r_g)
                            if has_pred_ndsm:
                                r_p = evaluate_patch_volume(gt_masks[stem], gt_ndsms[stem], pred_bld, pred_ndsms[stem], bnd_bits_map[stem], pixel_area)
                                r_p["domain"] = domains_map[stem]
                                pr_recs.append(r_p)

                del model, test_loader
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            s_gt = aggregate_patch_stats(
                {"height_source": "GT_nDSM", "arch": arch, "input_key": inp_key, "input_label": INPUT_LABELS[inp_key]},
                gt_recs,
                min_patch_vol_m3=args.min_patch_vol_m3,
            )
            summaries.append(s_gt)
            msg = (
                f"[OK] {arch:<13} | {INPUT_LABELS[inp_key]:<22} | "
                f"GT_nDSM: RVE={s_gt['global_rve_pct']:5.2f}%, E_abs={s_gt['pixel_abs_vol_err_pct_of_gt']:5.2f}% "
                f"(Bnd2={s_gt['share_boundary2_total_pct']:4.1f}%)"
            )
            if has_pred_ndsm and pr_recs:
                s_pr = aggregate_patch_stats(
                    {"height_source": "Pred_nDSM", "arch": arch, "input_key": inp_key, "input_label": INPUT_LABELS[inp_key]},
                    pr_recs,
                    min_patch_vol_m3=args.min_patch_vol_m3,
                )
                summaries.append(s_pr)
                msg += (
                    f" || Pred_nDSM: Bias={s_pr['global_bias_pct']:+6.2f}%, "
                    f"E_abs={s_pr['pixel_abs_vol_err_pct_of_gt']:5.2f}% (H_TP={s_pr['share_height_tp_pct']:4.1f}%)"
                )
            print(msg)

    # Sắp xếp đẹp: GT_nDSM trước, Pred_nDSM sau (Oracle đầu)
    arch_order = {"GT_Mask (Oracle)": 0, "UNet-R34": 1, "SegFormer-B2": 2, "ConvNeXtV2-T": 3, "CMX-B2": 4}
    inp_order = {"oracle": 0, "rgb": 1, "dsm": 2, "gt_ndsm": 3, "gt_eval_pred": 4, "pred_ndsm": 5}
    summaries.sort(key=lambda r: (0 if r["height_source"] == "GT_nDSM" else 1, arch_order.get(r["arch"], 99), inp_order.get(r["input_key"], 99)))

    md_text = generate_markdown_report(summaries, has_pred_ndsm=has_pred_ndsm)
    md_path = out_dir / "flair_volume_report.md"
    csv_path = out_dir / "flair_volume_summary.csv"
    json_path = out_dir / "flair_volume_decomposition.json"

    md_path.write_text(md_text, encoding="utf-8")
    write_csv(summaries, csv_path)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "FLAIR_HUB_1231_Test_Patches",
                "gsd_m": args.gsd,
                "pixel_area_m2": pixel_area,
                "checkpoint": args.ckpt,
                "summaries": summaries,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    plot_flair_volume_charts(summaries, out_dir)
    print(f"\n[DONE] Đã xuất báo cáo chẩn đoán thể tích FLAIR-HUB tại: {out_dir}")
    print(f"  - Markdown : {md_path}")
    print(f"  - CSV      : {csv_path}")
    print(f"  - JSON     : {json_path}")


if __name__ == "__main__":
    main()
