"""
Script đánh giá & phân rã chi tiết sai số Thể tích 3D Tòa nhà (3D Building Volume Estimation)
trên tập Test 14 bình đồ ISPRS Potsdam (6000 x 6000, GSD = 5 cm/px, ΔS = 0.0025 m²/pixel).

Mục tiêu cốt lõi — Chẩn đoán chính xác nguồn gốc sai số thể tích trước khi thiết kế mô hình cải tiến:
  1. Đánh giá đủ 4 tổ hợp thực nghiệm cho toàn bộ 19 cấu hình (4 kiến trúc x 5 đầu vào):
       - Chuẩn đối chiếu (GT)         : GT Mask × GT nDSM
       - Chỉ sai số độ cao (DSM2DTM)  : GT Mask × Pred nDSM
       - Chỉ sai số phân đoạn (Mask)  : Pred Mask (19 cấu hình) × GT nDSM
       - End-to-End hoàn chỉnh        : Pred Mask (19 cấu hình) × Pred nDSM
  2. Phân rã 100% ngân sách sai số thể tích tuyệt đối (E_abs, không bị bù trừ âm/dương):
       E_abs = V(FP_boundary) + V(FP_far) + V(FN_boundary) + V(FN_interior) + Sum_TP(|H_pred - H_gt| * ΔS)
     trong đó:
       - Kiểm tra cả dải biên chuẩn BIoU (r = 5 px = 25 cm) lẫn dải biên rộng (r = 15 px = 75 cm)
       - Tách tiếp `FP_far` theo lớp GT gốc (Tree / Impervious / LowVeg / Car / Clutter) để biết
         chính xác đối tượng nào đang gây "rò rỉ thể tích" nhiều nhất!
  3. Đánh giá ở 2 cấp độ:
       - Cấp bình đồ (14 tiles): Tổng thể tích (m³), Global RVE (%), Mean Tile MAPE (%), Bias (%), RMSE (m³), R².
       - Cấp từng tòa nhà đơn lẻ (Instance-level qua Connected Components, diện tích >= 15 m²):
         MAPE (%), Median APE (%), R², và phân tích theo nhóm chiều cao mái (<8m / 8–15m / >15m).
  4. Xuất báo cáo Markdown + CSV + JSON + 3 biểu đồ chẩn đoán 300 DPI.

Cách chạy trên Server:
    python3 scripts/evaluate_potsdam_volume.py \
      --exp_root /home/work2/datct/experiments \
      --gt_cache_root /home/work2/datct/data/potsdam_512 \
      --gt_ndsm_dir /home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/test/ndsm \
      --pred_ndsm_dir /home/work2/datct/datasets/potsdam_dataset/potsdam_pred_ndsm/test/ndsm \
      --out_dir /home/work2/datct/experiments/potsdam_volume_analysis
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

try:
    from scipy import ndimage as ndi
except ImportError:
    ndi = None

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

Image.MAX_IMAGE_PIXELS = None

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Đồng bộ 100% với scripts/generate_report_charts.py
MODEL_REGISTRY: Dict[str, Dict[str, Optional[str]]] = {
    "UNet-R34": {
        "rgb": "unet_r34_rgb_baseline",
        "dsm": "unet_r34_rgb_dsm_ep100",
        "gt_ndsm": "unet_r34_rgb_ndsm_ep100",
        "gt_eval_pred": "unet_r34_rgb_ndsm_ep100_pred_ndsm",
        "pred_ndsm": "unet_r34_rgb_pred_ndsm_ep100",
    },
    "SegFormer-B2": {
        "rgb": "segformer_mit_b2_rgb_ep100",
        "dsm": "segformer_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "segformer_mit_b2_rgb_ndsm_ep100",
        "gt_eval_pred": "segformer_mit_b2_rgb_ndsm_ep100_pred_ndsm",
        "pred_ndsm": "segformer_mit_b2_rgb_pred_ndsm_ep100",
    },
    "ConvNeXtV2-T": {
        "rgb": "convnextv2_tiny_upernet_rgb_ep100",
        "dsm": "convnextv2_tiny_upernet_rgb_dsm_ep100",
        "gt_ndsm": "convnextv2_tiny_upernet_rgb_ndsm_ep100",
        "gt_eval_pred": "convnextv2_tiny_upernet_gt_ndsm_eval_on_pred_ndsm",
        "pred_ndsm": "convnextv2_tiny_upernet_rgb_pred_ndsm_ep100",
    },
    "CMX-B2": {
        "rgb": None,
        "dsm": "cmx_mit_b2_rgb_dsm_ep100",
        "gt_ndsm": "cmx_mit_b2_rgb_ndsm_ep100",
        "gt_eval_pred": "cmx_mit_b2_rgb_ndsm_ep100_eval_pred_ndsm",
        "pred_ndsm": "cmx_mit_b2_rgb_pred_ndsm_ep100",
    },
}

INPUT_LABELS: Dict[str, str] = {
    "rgb": "Chỉ RGB",
    "dsm": "RGB + DSM",
    "gt_ndsm": "RGB + GT nDSM",
    "gt_eval_pred": "Train GT → Test Pred",
    "pred_ndsm": "Train Pred → Test Pred",
}

DEFAULT_TEST_TILES: List[str] = [
    "2_13", "2_14", "3_13", "3_14", "4_13", "4_14", "4_15",
    "5_13", "5_14", "5_15", "6_13", "6_14", "6_15", "7_13",
]

DEFAULT_GRID_OFFSETS: List[int] = [
    0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488
]

POTSDAM_CLASS_NAMES: Dict[int, str] = {
    0: "Impervious",
    1: "Building",
    2: "LowVeg",
    3: "Tree",
    4: "Car",
    5: "Clutter",
}


def tile_id_to_2digit(tile_id: str) -> str:
    r, c = tile_id.split("_")
    return f"{int(r):02d}_{int(c):02d}"


def resolve_stitch_dir(exp_dir: Path) -> Optional[Path]:
    if not exp_dir.exists():
        return None
    if list(exp_dir.glob("top_potsdam_*_id_6000x6000.png")):
        return exp_dir
    for sub in (
        "stitched_6000x6000",
        "Mask_RGB_nDSM_Outputs/stitched_6000x6000",
        "Mask_RGB_DSM_Outputs/stitched_6000x6000",
        "Mask_RGB_Outputs/stitched_6000x6000",
    ):
        cand = exp_dir / sub
        if cand.is_dir() and list(cand.glob("top_potsdam_*_id_6000x6000.png")):
            return cand
    found = list(exp_dir.rglob("top_potsdam_*_id_6000x6000.png"))
    if found:
        non_bld = [f.parent for f in found if "eval_best_building_iou" not in f.parts]
        return non_bld[0] if non_bld else found[0].parent
    return None


def find_tile_pred_mask(stitch_dir: Path, tile_id: str) -> Optional[Path]:
    matches = sorted(stitch_dir.glob(f"top_potsdam_{tile_id}_*_id_6000x6000.png"))
    return matches[0] if matches else None


def load_tif_2d(path: Path) -> np.ndarray:
    try:
        import rasterio

        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
            nodata = src.nodata
        if nodata is not None and np.isfinite(nodata):
            arr = np.where(np.isclose(arr, float(nodata), atol=1e-3), np.nan, arr)
        return arr
    except ImportError:
        pass
    try:
        import tifffile

        return tifffile.imread(str(path)).astype(np.float32)
    except ImportError:
        return np.array(Image.open(path), dtype=np.float32)


def _pad_or_crop_to_shape(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if h == target_h and w == target_w:
        return arr
    out = arr
    if h < target_h or w < target_w:
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)
        out = np.pad(out, ((0, pad_h), (0, pad_w)), mode="edge")
    return out[:target_h, :target_w]


def _clean_ndsm(arr: np.ndarray) -> np.ndarray:
    invalid = ~np.isfinite(arr) | (arr < -100.0) | (arr > 500.0)
    if np.any(invalid):
        arr = arr.copy()
        arr[invalid] = 0.0
    return np.maximum(arr, 0.0).astype(np.float32)


def assemble_tile_from_cache(
    patch_dir: Path,
    tile_id: str,
    kind: str,
    tile_size: int = 6000,
    patch_size: int = 512,
    grid_offsets: List[int] = DEFAULT_GRID_OFFSETS,
) -> Optional[np.ndarray]:
    if not patch_dir.is_dir():
        return None
    if kind == "mask":
        full = np.full((tile_size, tile_size), 255, dtype=np.uint8)
    else:
        full = np.zeros((tile_size, tile_size), dtype=np.float32)
    found = False
    ext = ".png" if kind == "mask" else ".npy"
    for r_idx, py in enumerate(grid_offsets):
        for c_idx, px in enumerate(grid_offsets):
            stem = f"potsdam_{tile_id}_r{r_idx:02d}_c{c_idx:02d}_y{py:04d}_x{px:04d}"
            p = patch_dir / f"{stem}{ext}"
            if not p.is_file():
                continue
            if kind == "mask":
                patch = np.array(Image.open(p).convert("L"), dtype=np.uint8)
            else:
                patch = np.load(p).astype(np.float32)
            full[py : py + patch_size, px : px + patch_size] = patch
            found = True
    return full if found else None


def load_tile_ndsm(
    tile_id: str,
    tif_dir: Optional[Path],
    cache_root: Optional[Path],
    tile_size: int = 6000,
) -> Optional[np.ndarray]:
    """Ưu tiên đọc GeoTIFF 6000x6000 trực tiếp; nếu không có thì ghép từ cache 512x512 (.npy)."""
    code = tile_id_to_2digit(tile_id)
    if tif_dir is not None and tif_dir.exists():
        cand_names = [
            f"ndsm_potsdam_{code}.tif",
            f"ndsm_potsdam_{tile_id}.tif",
            f"dsm_potsdam_{code}_pred_ndsm.tif",
            f"dsm_potsdam_{tile_id}_pred_ndsm.tif",
            f"dsm_potsdam_{code}_ndsm.tif",
            f"{code}_pred_ndsm.tif",
            f"{tile_id}_pred_ndsm.tif",
        ]
        for name in cand_names:
            for sub in (tif_dir, tif_dir / "test" / "ndsm", tif_dir / "ndsm"):
                p = sub / name
                if p.is_file():
                    arr = _pad_or_crop_to_shape(load_tif_2d(p), tile_size, tile_size)
                    return _clean_ndsm(arr)
        # Fallback: tìm kiểu thư mục con dsm_potsdam_<code>/pred_ndsm.tif
        for sub in (tif_dir, tif_dir / "test"):
            p = sub / f"dsm_potsdam_{code}" / "pred_ndsm.tif"
            if p.is_file():
                arr = _pad_or_crop_to_shape(load_tif_2d(p), tile_size, tile_size)
                return _clean_ndsm(arr)

    if cache_root is not None:
        for sub in (cache_root / "test" / "ndsm", cache_root / "ndsm", cache_root):
            arr = assemble_tile_from_cache(sub, tile_id, kind="npy", tile_size=tile_size)
            if arr is not None:
                return _clean_ndsm(arr)
    return None


def _binary_morph_square(mask_bool: np.ndarray, radius: int, mode: str) -> np.ndarray:
    """Co (erode) hoặc giãn (dilate) hình vuông (2r+1)x(2r+1) nhanh O(r) bằng NumPy thuần."""
    pad_val = True if mode == "erode" else False
    pad = np.pad(mask_bool, ((radius, radius), (radius, radius)), mode="edge" if mode == "erode" else "constant", **({} if mode == "erode" else {"constant_values": pad_val}))
    h, w = mask_bool.shape
    k = 2 * radius + 1
    if mode == "erode":
        vert = np.ones((h, w + 2 * radius), dtype=bool)
        for dy in range(k):
            vert &= pad[dy : dy + h, :]
        out = np.ones((h, w), dtype=bool)
        for dx in range(k):
            out &= vert[:, dx : dx + w]
    else:
        vert = np.zeros((h, w + 2 * radius), dtype=bool)
        for dy in range(k):
            vert |= pad[dy : dy + h, :]
        out = np.zeros((h, w), dtype=bool)
        for dx in range(k):
            out |= vert[:, dx : dx + w]
    return out


def compute_boundary_bands(gt_bld: np.ndarray, radius: int) -> Tuple[np.ndarray, np.ndarray]:
    """Trả về (inner_band, outer_band) với độ dày `radius` pixel quanh ranh giới Building GT."""
    eroded = _binary_morph_square(gt_bld, radius=radius, mode="erode")
    dilated = _binary_morph_square(gt_bld, radius=radius, mode="dilate")
    inner_band = gt_bld & (~eroded)
    outer_band = dilated & (~gt_bld)
    return inner_band, outer_band


def extract_gt_instances(
    gt_bld: np.ndarray,
    gt_ndsm: np.ndarray,
    pixel_area: float,
    min_area_m2: float = 15.0,
) -> Tuple[Optional[np.ndarray], List[dict]]:
    """Tách từng tòa nhà đơn lẻ trên GT Mask bằng Connected Components (8-connected)."""
    if ndi is None:
        return None, []
    struct = np.ones((3, 3), dtype=np.int32)
    labels, n_comp = ndi.label(gt_bld, structure=struct)
    if n_comp == 0:
        return labels, []

    min_px = max(1, int(round(min_area_m2 / pixel_area)))
    counts = np.bincount(labels.ravel())
    # Tổng chiều cao & diện tích theo từng component trong 1 lượt bincount (cực nhanh trên 36M px!)
    h_sums = np.bincount(labels.ravel(), weights=gt_ndsm.ravel())

    instances: List[dict] = []
    for cid in range(1, n_comp + 1):
        px_cnt = int(counts[cid])
        if px_cnt < min_px:
            continue
        v_gt = float(h_sums[cid] * pixel_area)
        mean_h = float(h_sums[cid] / max(px_cnt, 1))
        if v_gt <= 1.0:
            continue
        instances.append(
            {
                "comp_id": cid,
                "area_m2": px_cnt * pixel_area,
                "mean_h_m": mean_h,
                "v_gt_m3": v_gt,
            }
        )
    return labels, instances


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def evaluate_single_tile_volume(
    gt_mask: np.ndarray,
    gt_bld: np.ndarray,
    gt_ndsm: np.ndarray,
    pred_bld: np.ndarray,
    eval_ndsm: np.ndarray,
    inner_r5: np.ndarray,
    outer_r5: np.ndarray,
    inner_r15: np.ndarray,
    outer_r15: np.ndarray,
    pixel_area: float,
    inst_labels: Optional[np.ndarray],
    gt_instances: List[dict],
) -> Tuple[dict, List[dict]]:
    """
    Tính đầy đủ chỉ số thể tích & phân rã 100% sai số cho 1 bình đồ.
    Lưu ý: chỉ tính trên pixel hợp lệ (gt_mask != 255).
    """
    valid = gt_mask != 255
    g_b = gt_bld & valid
    p_b = pred_bld & valid

    tp = g_b & p_b
    fp = (~g_b) & p_b
    fn = g_b & (~p_b)

    v_gt = float(np.sum(gt_ndsm[g_b], dtype=np.float64) * pixel_area)
    v_pred = float(np.sum(eval_ndsm[p_b], dtype=np.float64) * pixel_area)

    # Phân rã r = 5 px (25 cm — chuẩn BIoU)
    fp_bnd5 = fp & outer_r5
    fp_far5 = fp & (~outer_r5)
    fn_bnd5 = fn & inner_r5
    fn_int5 = fn & (~inner_r5)

    v_fp_bnd5 = float(np.sum(eval_ndsm[fp_bnd5], dtype=np.float64) * pixel_area)
    v_fp_far5 = float(np.sum(eval_ndsm[fp_far5], dtype=np.float64) * pixel_area)
    v_fn_bnd5 = float(np.sum(gt_ndsm[fn_bnd5], dtype=np.float64) * pixel_area)
    v_fn_int5 = float(np.sum(gt_ndsm[fn_int5], dtype=np.float64) * pixel_area)

    # Phân rã r = 15 px (75 cm — kiểm tra vùng biên mở rộng)
    v_fp_bnd15 = float(np.sum(eval_ndsm[fp & outer_r15], dtype=np.float64) * pixel_area)
    v_fp_far15 = float(np.sum(eval_ndsm[fp & (~outer_r15)], dtype=np.float64) * pixel_area)
    v_fn_bnd15 = float(np.sum(gt_ndsm[fn & inner_r15], dtype=np.float64) * pixel_area)
    v_fn_int15 = float(np.sum(gt_ndsm[fn & (~inner_r15)], dtype=np.float64) * pixel_area)

    # Sai số độ cao trên vùng TP
    diff_tp = eval_ndsm[tp].astype(np.float64) - gt_ndsm[tp].astype(np.float64)
    v_h_tp_signed = float(np.sum(diff_tp) * pixel_area)
    v_h_tp_abs = float(np.sum(np.abs(diff_tp)) * pixel_area)

    # Phân rã FP theo lớp GT gốc (Impervious=0, LowVeg=2, Tree=3, Car=4, Clutter=5)
    fp_by_class: Dict[str, float] = {}
    for cid, cname in POTSDAM_CLASS_NAMES.items():
        if cid == 1:
            continue
        m_c = fp & (gt_mask == cid)
        fp_by_class[cname] = float(np.sum(eval_ndsm[m_c], dtype=np.float64) * pixel_area)

    # Tổng sai số tuyệt đối cấp pixel (không bị bù trừ)
    e_abs_total = v_fp_bnd5 + v_fp_far5 + v_fn_bnd5 + v_fn_int5 + v_h_tp_abs

    # Chỉ số IoU diện tích Building trên bình đồ
    tp_px = int(np.count_nonzero(tp))
    fp_px = int(np.count_nonzero(fp))
    fn_px = int(np.count_nonzero(fn))

    # Đánh giá cấp từng tòa nhà đơn lẻ (trong footprint của mỗi GT instance + phần dự đoán giao cắt)
    # Đo thể tích dự đoán nằm trên footprint GT từng tòa nhà (đánh giá độ đầy + chiều cao từng tòa)
    inst_records: List[dict] = []
    if inst_labels is not None and gt_instances:
        pred_vol_map = np.where(p_b, eval_ndsm, 0.0).astype(np.float64)
        pred_h_sums = np.bincount(inst_labels.ravel(), weights=pred_vol_map.ravel(), minlength=int(inst_labels.max()) + 1)
        for inst in gt_instances:
            cid = inst["comp_id"]
            v_p_inst = float(pred_h_sums[cid] * pixel_area)
            v_g_inst = inst["v_gt_m3"]
            ape = abs(v_p_inst - v_g_inst) / max(v_g_inst, 1e-6) * 100.0
            inst_records.append(
                {
                    "v_gt_m3": v_g_inst,
                    "v_pred_m3": v_p_inst,
                    "mean_h_m": inst["mean_h_m"],
                    "area_m2": inst["area_m2"],
                    "ape_pct": ape,
                    "signed_err_pct": (v_p_inst - v_g_inst) / max(v_g_inst, 1e-6) * 100.0,
                }
            )

    tile_stats = {
        "v_gt_m3": v_gt,
        "v_pred_m3": v_pred,
        "v_net_err_m3": v_pred - v_gt,
        "rve_pct": abs(v_pred - v_gt) / max(v_gt, 1e-6) * 100.0,
        "bias_pct": (v_pred - v_gt) / max(v_gt, 1e-6) * 100.0,
        "e_abs_total_m3": e_abs_total,
        "e_abs_rel_pct": e_abs_total / max(v_gt, 1e-6) * 100.0,
        "v_fp_bnd5_m3": v_fp_bnd5,
        "v_fp_far5_m3": v_fp_far5,
        "v_fn_bnd5_m3": v_fn_bnd5,
        "v_fn_int5_m3": v_fn_int5,
        "v_fp_bnd15_m3": v_fp_bnd15,
        "v_fp_far15_m3": v_fp_far15,
        "v_fn_bnd15_m3": v_fn_bnd15,
        "v_fn_int15_m3": v_fn_int15,
        "v_h_tp_signed_m3": v_h_tp_signed,
        "v_h_tp_abs_m3": v_h_tp_abs,
        "fp_by_class": fp_by_class,
        "tp_px": tp_px,
        "fp_px": fp_px,
        "fn_px": fn_px,
    }
    return tile_stats, inst_records


def aggregate_config_stats(
    cfg_meta: dict,
    tile_records: List[dict],
    inst_records: List[dict],
) -> dict:
    v_gt_arr = np.array([t["v_gt_m3"] for t in tile_records], dtype=np.float64)
    v_pr_arr = np.array([t["v_pred_m3"] for t in tile_records], dtype=np.float64)
    tot_gt = float(np.sum(v_gt_arr))
    tot_pr = float(np.sum(v_pr_arr))

    sum_keys = [
        "e_abs_total_m3",
        "v_fp_bnd5_m3", "v_fp_far5_m3", "v_fn_bnd5_m3", "v_fn_int5_m3",
        "v_fp_bnd15_m3", "v_fp_far15_m3", "v_fn_bnd15_m3", "v_fn_int15_m3",
        "v_h_tp_signed_m3", "v_h_tp_abs_m3",
    ]
    sums = {k: float(sum(t[k] for t in tile_records)) for k in sum_keys}
    e_abs = max(sums["e_abs_total_m3"], 1e-9)

    fp_cls_totals: Dict[str, float] = {}
    for cid, cname in POTSDAM_CLASS_NAMES.items():
        if cid == 1:
            continue
        fp_cls_totals[cname] = float(sum(t["fp_by_class"].get(cname, 0.0) for t in tile_records))
    tot_fp = max(sums["v_fp_bnd5_m3"] + sums["v_fp_far5_m3"], 1e-9)

    tp_tot = sum(t["tp_px"] for t in tile_records)
    fp_tot = sum(t["fp_px"] for t in tile_records)
    fn_tot = sum(t["fn_px"] for t in tile_records)
    bld_iou = tp_tot / max(tp_tot + fp_tot + fn_tot, 1) * 100.0

    # Phân tích Instance-level + Height Bins (<8m, 8-15m, >15m)
    inst_summary = {}
    if inst_records:
        ig = np.array([x["v_gt_m3"] for x in inst_records], dtype=np.float64)
        ip = np.array([x["v_pred_m3"] for x in inst_records], dtype=np.float64)
        apes = np.array([x["ape_pct"] for x in inst_records], dtype=np.float64)
        mh = np.array([x["mean_h_m"] for x in inst_records], dtype=np.float64)
        inst_summary = {
            "n_buildings": len(inst_records),
            "inst_mape_pct": round(float(np.mean(apes)), 2),
            "inst_median_ape_pct": round(float(np.median(apes)), 2),
            "inst_r2": round(r2_score_np(ig, ip), 4),
            "inst_mape_low_lt8m": round(float(np.mean(apes[mh < 8.0])), 2) if np.any(mh < 8.0) else None,
            "inst_mape_mid_8_15m": round(float(np.mean(apes[(mh >= 8.0) & (mh < 15.0)])), 2) if np.any((mh >= 8.0) & (mh < 15.0)) else None,
            "inst_mape_high_ge15m": round(float(np.mean(apes[mh >= 15.0])), 2) if np.any(mh >= 15.0) else None,
        }

    return {
        **cfg_meta,
        "num_tiles": len(tile_records),
        "building_iou_pct": round(bld_iou, 2),
        "total_v_gt_m3": round(tot_gt, 1),
        "total_v_pred_m3": round(tot_pr, 1),
        "global_rve_pct": round(abs(tot_pr - tot_gt) / max(tot_gt, 1e-6) * 100.0, 2),
        "global_bias_pct": round((tot_pr - tot_gt) / max(tot_gt, 1e-6) * 100.0, 2),
        "tile_mape_pct": round(float(np.mean([t["rve_pct"] for t in tile_records])), 2),
        "tile_mae_m3": round(float(np.mean(np.abs(v_pr_arr - v_gt_arr))), 1),
        "tile_rmse_m3": round(float(np.sqrt(np.mean((v_pr_arr - v_gt_arr) ** 2))), 1),
        "tile_r2": round(r2_score_np(v_gt_arr, v_pr_arr), 4),
        "pixel_abs_vol_err_m3": round(sums["e_abs_total_m3"], 1),
        "pixel_abs_vol_err_pct_of_gt": round(sums["e_abs_total_m3"] / max(tot_gt, 1e-6) * 100.0, 2),
        # Tỷ trọng % từng nguồn sai số trong tổng E_abs (= 100%) với dải biên 5px (25cm)
        "share_fp_bnd5_pct": round(sums["v_fp_bnd5_m3"] / e_abs * 100.0, 2),
        "share_fp_far5_pct": round(sums["v_fp_far5_m3"] / e_abs * 100.0, 2),
        "share_fn_bnd5_pct": round(sums["v_fn_bnd5_m3"] / e_abs * 100.0, 2),
        "share_fn_int5_pct": round(sums["v_fn_int5_m3"] / e_abs * 100.0, 2),
        "share_boundary5_total_pct": round((sums["v_fp_bnd5_m3"] + sums["v_fn_bnd5_m3"]) / e_abs * 100.0, 2),
        "share_non_boundary5_total_pct": round((sums["v_fp_far5_m3"] + sums["v_fn_int5_m3"]) / e_abs * 100.0, 2),
        "share_height_tp_pct": round(sums["v_h_tp_abs_m3"] / e_abs * 100.0, 2),
        # Kiểm tra dải biên rộng 15px (75cm)
        "share_boundary15_total_pct": round((sums["v_fp_bnd15_m3"] + sums["v_fn_bnd15_m3"]) / e_abs * 100.0, 2),
        # Khối lượng tuyệt đối từng thành phần (m3)
        "v_fp_total_m3": round(sums["v_fp_bnd5_m3"] + sums["v_fp_far5_m3"], 1),
        "v_fn_total_m3": round(sums["v_fn_bnd5_m3"] + sums["v_fn_int5_m3"], 1),
        "v_h_tp_signed_m3": round(sums["v_h_tp_signed_m3"], 1),
        "v_h_tp_abs_m3": round(sums["v_h_tp_abs_m3"], 1),
        # Phân rã FP theo lớp GT gốc (% trong tổng FP volume)
        "fp_from_Tree_pct": round(fp_cls_totals["Tree"] / tot_fp * 100.0, 1),
        "fp_from_Impervious_pct": round(fp_cls_totals["Impervious"] / tot_fp * 100.0, 1),
        "fp_from_Clutter_pct": round(fp_cls_totals["Clutter"] / tot_fp * 100.0, 1),
        "fp_from_LowVeg_pct": round(fp_cls_totals["LowVeg"] / tot_fp * 100.0, 1),
        "fp_from_Car_pct": round(fp_cls_totals["Car"] / tot_fp * 100.0, 1),
        **inst_summary,
    }


def generate_markdown_report(
    summaries: List[dict],
    has_pred_ndsm: bool,
) -> str:
    lines: List[str] = []
    lines.append("# Báo Cáo Đánh Giá & Phân Rã Sai Số Thể Tích 3D Tòa Nhà (ISPRS Potsdam — 14 Bình Đồ Test)")
    lines.append("")
    lines.append("- **Công thức tích phân:** $V_{\\text{Building}} = \\sum_{(y,x)\\in \\widehat{\\Omega}_{\\text{Bld}}} H_{\\text{nDSM}}(y,x)\\cdot \\Delta S$, với $\\Delta S = 0.05 \\times 0.05 = 0.0025\\text{ m}^2/\\text{px}$.")
    lines.append("- **Ý nghĩa `E_abs (%)`:** Tổng sai số thể tích cấp pixel *không bù trừ âm/dương* chia cho $V_{\\text{GT}}$ — thước đo trung thực nhất để biết mô hình sai thực sự ở đâu.")
    lines.append("- **Tỷ trọng 5 thành phần (tổng = 100% `E_abs`):** `Bnd-FP (5px)` + `Far-FP` + `Bnd-FN (5px)` + `Int-FN` + `Height-TP (DSM2DTM)`.")
    lines.append("")

    gt_rows = [s for s in summaries if s["height_source"] == "GT_nDSM"]
    pr_rows = [s for s in summaries if s["height_source"] == "Pred_nDSM"]

    # BẢNG 1: SEGMENTATION-ONLY (x GT nDSM)
    lines.append("## 1. Tác Động Của Riêng Mô Hình Phân Đoạn (`Pred Mask × GT nDSM` — Loại Trừ Sai Số Chiều Cao)")
    lines.append("")
    lines.append("| Kiến trúc | Đầu vào Mask | Bld IoU | Global RVE | Bias (%) | Tile MAPE | Tile RMSE ($m^3$) | $R^2$ | **E_abs / GT** | **Biên 5px (%)** | **Biên 15px (%)** | **Ngoài biên FP+FN (%)** | Inst MAPE |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in gt_rows:
        lines.append(
            f"| {r['arch']} | {r['input_label']} | {r['building_iou_pct']:.2f}% | "
            f"**{r['global_rve_pct']:.2f}%** | {r['global_bias_pct']:+.2f}% | {r['tile_mape_pct']:.2f}% | "
            f"{r['tile_rmse_m3']:,.1f} | {r['tile_r2']:.4f} | **{r['pixel_abs_vol_err_pct_of_gt']:.2f}%** | "
            f"{r['share_boundary5_total_pct']:.1f}% | {r['share_boundary15_total_pct']:.1f}% | "
            f"**{r['share_non_boundary5_total_pct']:.1f}%** | {r.get('inst_mape_pct', '—')}% |"
        )
    lines.append("")

    # BẢNG 2: END-TO-END (x Pred nDSM từ DSM2DTM)
    if has_pred_ndsm and pr_rows:
        lines.append("## 2. Pipeline Thực Tế End-to-End (`Mask × Pred nDSM [DSM2DTM]`) — So Sánh `Height-Only` vs `Full Pipeline`")
        lines.append("")
        lines.append("| Kiến trúc | Đầu vào Mask | Bld IoU | Global RVE | Bias (%) | Tile MAPE | Tile RMSE ($m^3$) | $R^2$ | **E_abs / GT** | **Biên 5px (%)** | **Lõi/Xa biên (%)** | **Height-TP (%)** | Inst MAPE |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in pr_rows:
            lines.append(
                f"| {r['arch']} | {r['input_label']} | {r['building_iou_pct']:.2f}% | "
                f"**{r['global_rve_pct']:.2f}%** | {r['global_bias_pct']:+.2f}% | {r['tile_mape_pct']:.2f}% | "
                f"{r['tile_rmse_m3']:,.1f} | {r['tile_r2']:.4f} | **{r['pixel_abs_vol_err_pct_of_gt']:.2f}%** | "
                f"{r['share_boundary5_total_pct']:.1f}% | {r['share_non_boundary5_total_pct']:.1f}% | "
                f"**{r['share_height_tp_pct']:.1f}%** | {r.get('inst_mape_pct', '—')}% |"
            )
        lines.append("")

    # BẢNG 3: PHÂN RÃ CHI TIẾT NGUỒN SAI SỐ FP/FN + LỚP GÂY RÒ RỈ FP
    lines.append("## 3. Chẩn Đoán Chi Tiết Nguồn Sai Số (Biên vs Lõi vs Lớp GT Gây Rò Rỉ Thể Tích FP)")
    lines.append("")
    lines.append("| Nguồn độ cao | Kiến trúc | Đầu vào | FP Biên 5px (%) | FP Xa biên (%) | FN Biên 5px (%) | FN Lõi (%) | Height TP (%) | FP từ `Tree` | FP từ `Imp` | FP từ `Clutter` | FP từ `LowVeg` |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in summaries:
        if r["arch"] == "GT_Mask (Oracle)":
            continue
        lines.append(
            f"| {r['height_source']} | {r['arch']} | {r['input_label']} | "
            f"{r['share_fp_bnd5_pct']:.1f}% | {r['share_fp_far5_pct']:.1f}% | "
            f"{r['share_fn_bnd5_pct']:.1f}% | {r['share_fn_int5_pct']:.1f}% | "
            f"{r['share_height_tp_pct']:.1f}% | "
            f"**{r['fp_from_Tree_pct']:.1f}%** | {r['fp_from_Impervious_pct']:.1f}% | "
            f"{r['fp_from_Clutter_pct']:.1f}% | {r['fp_from_LowVeg_pct']:.1f}% |"
        )
    lines.append("")

    # BẢNG 4: PHÂN TÍCH CẤP TỪNG TÒA NHÀ ĐƠN LẺ THEO CHIỀU CAO MÁI
    if any("inst_mape_pct" in r for r in summaries):
        lines.append("## 4. Sai Số Cấp Từng Tòa Nhà Đơn Lẻ (Instance-Level, Diện Tích ≥ 15 $m^2$) Theo Nhóm Chiều Cao")
        lines.append("")
        lines.append("| Nguồn độ cao | Kiến trúc | Đầu vào | Số tòa nhà | Inst MAPE | Median APE | Inst $R^2$ | Nhà thấp (<8m) | Trung bình (8–15m) | Cao (>15m) |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in summaries:
            if "inst_mape_pct" not in r:
                continue
            lines.append(
                f"| {r['height_source']} | {r['arch']} | {r['input_label']} | {r['n_buildings']} | "
                f"{r['inst_mape_pct']:.2f}% | {r['inst_median_ape_pct']:.2f}% | {r['inst_r2']:.4f} | "
                f"{r.get('inst_mape_low_lt8m', '—')}% | {r.get('inst_mape_mid_8_15m', '—')}% | {r.get('inst_mape_high_ge15m', '—')}% |"
            )
        lines.append("")

    return "\n".join(lines)


def plot_diagnostic_charts(
    summaries: List[dict],
    per_tile_rows: List[dict],
    out_dir: Path,
) -> None:
    if plt is None:
        print("[SKIP] Không có matplotlib — bỏ qua vẽ biểu đồ chẩn đoán thể tích.")
        return

    # 1. Biểu đồ phân rã nguồn sai số (Stacked Horizontal Bar 100%) cho các cấu hình chính
    target_rows = [
        r for r in summaries
        if r["height_source"] == "Pred_nDSM" and r["input_key"] in ("rgb", "dsm", "gt_ndsm", "gt_eval_pred", "pred_ndsm")
    ]
    if not target_rows:
        target_rows = [r for r in summaries if r["height_source"] == "GT_nDSM"]

    if target_rows:
        fig, ax = plt.subplots(figsize=(13.5, max(5.5, 0.42 * len(target_rows) + 1.8)))
        labels = [f"{r['arch']} | {r['input_label']}" for r in target_rows]
        y = np.arange(len(labels))

        parts = [
            ("Biên FP (5px)", [r["share_fp_bnd5_pct"] for r in target_rows], "#e67e22"),
            ("Xa biên FP (Cây/Đường/Clutter)", [r["share_fp_far5_pct"] for r in target_rows], "#c0392b"),
            ("Biên FN (5px)", [r["share_fn_bnd5_pct"] for r in target_rows], "#5dade2"),
            ("Lõi FN (Bỏ sót mái/tòa nhà)", [r["share_fn_int5_pct"] for r in target_rows], "#1f618d"),
            ("Sai số độ cao TP (DSM2DTM)", [r["share_height_tp_pct"] for r in target_rows], "#27ae60"),
        ]
        left = np.zeros(len(target_rows))
        for name, vals, col in parts:
            v_arr = np.array(vals, dtype=np.float64)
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
        ax.set_title("Phân rã 100% nguồn gốc sai số Thể tích 3D Tòa nhà (ISPRS Potsdam — 14 bình đồ Test)", fontsize=12.5, fontweight="bold", pad=12)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.8, frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p1 = out_dir / "vol_fig1_error_decomposition.png"
        plt.savefig(p1, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Biểu đồ phân rã sai số -> {p1}")

    # 2. Biểu đồ Scatter V_GT vs V_Pred theo 14 bình đồ cho cấu hình End-to-End tốt nhất vs Chỉ RGB
    pr_models = [r for r in summaries if r["height_source"] == "Pred_nDSM" and r["arch"] != "GT_Mask (Oracle)"]
    if pr_models:
        best_e2e = min(pr_models, key=lambda r: r["tile_mape_pct"])
        best_key = (best_e2e["height_source"], best_e2e["arch"], best_e2e["input_key"])
        rgb_candidates = [r for r in pr_models if r["arch"] == best_e2e["arch"] and r["input_key"] == "rgb"]
        if not rgb_candidates:
            rgb_candidates = [r for r in pr_models if r["input_key"] == "rgb"]

        compare_list = []
        if rgb_candidates:
            r0 = rgb_candidates[0]
            compare_list.append((r0, "#7f8c8d", "o"))
        compare_list.append((best_e2e, "#27ae60", "*"))

        fig, ax = plt.subplots(figsize=(7.6, 6.8))
        max_v = 0.0
        for r_meta, col, mk in compare_list:
            key = (r_meta["height_source"], r_meta["arch"], r_meta["input_key"])
            pts = [t for t in per_tile_rows if (t["height_source"], t["arch"], t["input_key"]) == key]
            xg = np.array([t["v_gt_m3"] / 1000.0 for t in pts])
            xp = np.array([t["v_pred_m3"] / 1000.0 for t in pts])
            max_v = max(max_v, float(xg.max()), float(xp.max()))
            lbl = f"{r_meta['arch']} ({r_meta['input_label']}): MAPE={r_meta['tile_mape_pct']:.2f}%, R²={r_meta['tile_r2']:.4f}"
            ax.scatter(xg, xp, c=col, marker=mk, s=110 if mk == "*" else 65, edgecolors="black", linewidths=0.7, label=lbl, zorder=4)
        ax.plot([0, max_v * 1.06], [0, max_v * 1.06], "r--", linewidth=1.2, label="Đường chuẩn y = x", zorder=2)
        ax.set_xlabel("Thể tích GT thực tế (×1.000 m³)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Thể tích dự đoán End-to-End (×1.000 m³)", fontsize=10.5, fontweight="bold")
        ax.set_title("Đối chiếu Thể tích 3D theo 14 bình đồ Test (ISPRS Potsdam)", fontsize=12.0, fontweight="bold", pad=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8.8, frameon=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        p2 = out_dir / "vol_fig2_tile_scatter_best_e2e.png"
        plt.savefig(p2, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Biểu đồ Scatter -> {p2}")


def write_csv(rows: List[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đánh giá & phân rã sai số Thể tích 3D Tòa nhà trên 14 bình đồ Test ISPRS Potsdam."
    )
    parser.add_argument("--exp_root", type=str, default="/home/work2/datct/experiments")
    parser.add_argument("--gt_cache_root", type=str, default="/home/work2/datct/data/potsdam_512")
    parser.add_argument("--pred_ndsm_cache_root", type=str, default="/home/work2/datct/data/potsdam_512_pred_ndsm")
    parser.add_argument(
        "--gt_ndsm_dir",
        type=str,
        default="/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters/test/ndsm",
        help="Thư mục chứa GeoTIFF GT nDSM 6000x6000 (fallback sang gt_cache_root nếu không thấy)",
    )
    parser.add_argument(
        "--pred_ndsm_dir",
        type=str,
        default="/home/work2/datct/datasets/potsdam_dataset/potsdam_pred_ndsm/test/ndsm",
        help="Thư mục chứa GeoTIFF Pred nDSM 6000x6000 (fallback sang pred_ndsm_cache_root nếu không thấy)",
    )
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--tiles", nargs="+", default=DEFAULT_TEST_TILES)
    parser.add_argument("--gsd", type=float, default=0.05, help="Độ phân giải mặt đất (m/px), Potsdam = 0.05")
    parser.add_argument("--min_inst_area_m2", type=float, default=15.0, help="Diện tích tối thiểu của 1 tòa nhà đơn lẻ (m²)")
    args = parser.parse_args()

    exp_root = Path(args.exp_root)
    gt_cache_root = Path(args.gt_cache_root)
    pred_cache_root = Path(args.pred_ndsm_cache_root) if args.pred_ndsm_cache_root else None
    gt_ndsm_dir = Path(args.gt_ndsm_dir) if args.gt_ndsm_dir else None
    pred_ndsm_dir = Path(args.pred_ndsm_dir) if args.pred_ndsm_dir else None
    out_dir = Path(args.out_dir) if args.out_dir else (exp_root / "potsdam_volume_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    pixel_area = args.gsd * args.gsd

    # 1. Lập danh sách cấu hình có thư mục stitched_6000x6000 hợp lệ
    active_models: List[Tuple[str, str, str, Path]] = []
    for arch, inp_map in MODEL_REGISTRY.items():
        for inp_key, folder in inp_map.items():
            if folder is None:
                continue
            sdir = resolve_stitch_dir(exp_root / folder)
            if sdir is None:
                print(f"[SKIP] Không thấy stitched_6000x6000 cho {arch} | {inp_key} ({folder})")
                continue
            active_models.append((arch, inp_key, INPUT_LABELS[inp_key], sdir))

    print(f"[INFO] Phát hiện {len(active_models)} cấu hình Potsdam có sẵn stitched_6000x6000 | {len(args.tiles)} bình đồ Test.")

    # Bộ tích lũy theo key = (height_source, arch, input_key)
    tile_acc: Dict[Tuple[str, str, str], List[dict]] = {}
    inst_acc: Dict[Tuple[str, str, str], List[dict]] = {}
    meta_map: Dict[Tuple[str, str, str], dict] = {}
    per_tile_export: List[dict] = []
    has_pred_ndsm_any = False

    def _record(key: Tuple[str, str, str], meta: dict, tile_id: str, t_stat: dict, i_recs: List[dict]):
        if key not in tile_acc:
            tile_acc[key] = []
            inst_acc[key] = []
            meta_map[key] = meta
        tile_acc[key].append(t_stat)
        inst_acc[key].extend(i_recs)
        per_tile_export.append(
            {
                "tile_id": tile_id,
                **meta,
                "v_gt_m3": round(t_stat["v_gt_m3"], 1),
                "v_pred_m3": round(t_stat["v_pred_m3"], 1),
                "rve_pct": round(t_stat["rve_pct"], 2),
                "bias_pct": round(t_stat["bias_pct"], 2),
                "e_abs_rel_pct": round(t_stat["e_abs_rel_pct"], 2),
            }
        )

    # 2. Duyệt từng bình đồ (tối ưu RAM < 1.5 GB, chỉ tính boundary & connected components 1 lần/tile!)
    for idx_t, tile_id in enumerate(args.tiles, 1):
        gt_mask = assemble_tile_from_cache(gt_cache_root / "test" / "masks", tile_id, kind="mask")
        if gt_mask is None:
            print(f"[WARN] Không ghép được GT Mask cho bình đồ {tile_id}, bỏ qua.")
            continue
        gt_ndsm = load_tile_ndsm(tile_id, gt_ndsm_dir, gt_cache_root)
        if gt_ndsm is None:
            print(f"[WARN] Không nạp được GT nDSM cho bình đồ {tile_id}, bỏ qua.")
            continue
        pred_ndsm = load_tile_ndsm(tile_id, pred_ndsm_dir, pred_cache_root)
        if pred_ndsm is not None:
            has_pred_ndsm_any = True

        gt_bld = (gt_mask == 1)
        inner_r5, outer_r5 = compute_boundary_bands(gt_bld, radius=5)
        inner_r15, outer_r15 = compute_boundary_bands(gt_bld, radius=15)
        inst_labels, gt_instances = extract_gt_instances(
            gt_bld, gt_ndsm, pixel_area=pixel_area, min_area_m2=args.min_inst_area_m2
        )

        print(
            f"[{idx_t:02d}/{len(args.tiles):02d}] Bình đồ {tile_id}: "
            f"V_GT={np.sum(gt_ndsm[gt_bld]) * pixel_area:,.0f} m³ | "
            f"Tòa nhà (>= {args.min_inst_area_m2:.0f}m²): {len(gt_instances)} | "
            f"Pred nDSM: {'OK' if pred_ndsm is not None else 'NONE'}"
        )

        # (a) Oracle Height-only: GT Mask × Pred nDSM
        if pred_ndsm is not None:
            k_ora = ("Pred_nDSM", "GT_Mask (Oracle)", "GT Mask (Chỉ sai số DSM2DTM)")
            m_ora = {"height_source": "Pred_nDSM", "arch": "GT_Mask (Oracle)", "input_key": "oracle", "input_label": "GT Mask (Chỉ sai số DSM2DTM)"}
            ts, ir = evaluate_single_tile_volume(
                gt_mask, gt_bld, gt_ndsm, gt_bld, pred_ndsm,
                inner_r5, outer_r5, inner_r15, outer_r15, pixel_area, inst_labels, gt_instances,
            )
            _record(k_ora, m_ora, tile_id, ts, ir)

        # (b) 19 mô hình phân đoạn × GT nDSM và × Pred nDSM
        for arch, inp_key, inp_label, sdir in active_models:
            pred_p = find_tile_pred_mask(sdir, tile_id)
            if pred_p is None:
                continue
            pred_id = np.array(Image.open(pred_p).convert("L"), dtype=np.uint8)
            pred_id = _pad_or_crop_to_shape(pred_id, gt_mask.shape[0], gt_mask.shape[1])
            pred_bld = (pred_id == 1)

            # Segmentation-only (× GT nDSM)
            k_gt = ("GT_nDSM", arch, inp_key)
            m_gt = {"height_source": "GT_nDSM", "arch": arch, "input_key": inp_key, "input_label": inp_label}
            ts_gt, ir_gt = evaluate_single_tile_volume(
                gt_mask, gt_bld, gt_ndsm, pred_bld, gt_ndsm,
                inner_r5, outer_r5, inner_r15, outer_r15, pixel_area, inst_labels, gt_instances,
            )
            _record(k_gt, m_gt, tile_id, ts_gt, ir_gt)

            # End-to-End (× Pred nDSM)
            if pred_ndsm is not None:
                k_pr = ("Pred_nDSM", arch, inp_key)
                m_pr = {"height_source": "Pred_nDSM", "arch": arch, "input_key": inp_key, "input_label": inp_label}
                ts_pr, ir_pr = evaluate_single_tile_volume(
                    gt_mask, gt_bld, gt_ndsm, pred_bld, pred_ndsm,
                    inner_r5, outer_r5, inner_r15, outer_r15, pixel_area, inst_labels, gt_instances,
                )
                _record(k_pr, m_pr, tile_id, ts_pr, ir_pr)

    # 3. Tổng hợp & xuất báo cáo
    summaries: List[dict] = []
    # Sắp xếp đẹp: GT_nDSM trước, rồi Pred_nDSM (Oracle đầu tiên)
    arch_order = {"GT_Mask (Oracle)": 0, "UNet-R34": 1, "SegFormer-B2": 2, "ConvNeXtV2-T": 3, "CMX-B2": 4}
    inp_order = {"oracle": 0, "rgb": 1, "dsm": 2, "gt_ndsm": 3, "gt_eval_pred": 4, "pred_ndsm": 5}
    sorted_keys = sorted(
        tile_acc.keys(),
        key=lambda k: (0 if k[0] == "GT_nDSM" else 1, arch_order.get(k[1], 99), inp_order.get(k[2], 99)),
    )
    for k in sorted_keys:
        summaries.append(aggregate_config_stats(meta_map[k], tile_acc[k], inst_acc[k]))

    md_text = generate_markdown_report(summaries, has_pred_ndsm=has_pred_ndsm_any)
    md_path = out_dir / "potsdam_volume_report.md"
    sum_csv = out_dir / "potsdam_volume_summary.csv"
    tile_csv = out_dir / "potsdam_volume_per_tile.csv"
    json_path = out_dir / "potsdam_volume_decomposition.json"

    md_path.write_text(md_text, encoding="utf-8")
    write_csv(summaries, sum_csv)
    write_csv(per_tile_export, tile_csv)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "ISPRS_Potsdam_14_Test_Tiles",
                "gsd_m": args.gsd,
                "pixel_area_m2": pixel_area,
                "min_instance_area_m2": args.min_inst_area_m2,
                "summaries": summaries,
                "per_tile": per_tile_export,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    plot_diagnostic_charts(summaries, per_tile_export, out_dir)

    # In tóm tắt chẩn đoán nhanh ra console
    print("\n" + "=" * 126)
    print("CHẨN ĐOÁN NHANH THỂ TÍCH 3D TÒA NHÀ (ISPRS POTSDAM — 14 BÌNH ĐỒ TEST)")
    print("=" * 126)
    print(
        f"{'Height':<9} | {'Kiến trúc':<16} | {'Đầu vào':<22} | {'RVE':>6} | {'Bias':>7} | "
        f"{'MAPE':>6} | {'E_abs%':>6} | {'Bnd5%':>6} | {'NonB%':>6} | {'H_TP%':>6} | {'FP_Tr%':>6}"
    )
    print("-" * 126)
    for r in summaries:
        print(
            f"{r['height_source']:<9} | {r['arch']:<16} | {r['input_label']:<22} | "
            f"{r['global_rve_pct']:>5.2f}% | {r['global_bias_pct']:>+6.2f}% | "
            f"{r['tile_mape_pct']:>5.2f}% | {r['pixel_abs_vol_err_pct_of_gt']:>5.2f}% | "
            f"{r['share_boundary5_total_pct']:>5.1f}% | {r['share_non_boundary5_total_pct']:>5.1f}% | "
            f"{r['share_height_tp_pct']:>5.1f}% | {r['fp_from_Tree_pct']:>5.1f}%"
        )
    print("=" * 126)
    print(f"[DONE] Đã xuất báo cáo chẩn đoán thể tích tại: {out_dir}")
    print(f"  - Markdown : {md_path}")
    print(f"  - Summary  : {sum_csv}")
    print(f"  - Per-Tile : {tile_csv}")
    print(f"  - JSON     : {json_path}")


if __name__ == "__main__":
    main()
