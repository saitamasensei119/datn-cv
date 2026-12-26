"""
Script kiểm toán chất lượng dữ liệu đầu vào & tiền xử lý trên toàn bộ 4.023 mảnh FLAIR-HUB
(Train 2.196 / Val 596 / Test 1.231 — 6 tỉnh: D004, D006, D020, D063, D012, D083)
nhằm truy vết chính xác lỗi đến từ ĐÂU:

  NHÓM A — LỖI NỘI TẠI TỪ DỮ LIỆU GỐC (IGN / CẢM BIẾN / NHÃN):
    1. Nghịch lý độ cao trên lớp nền (Ground-Class High nDSM Anomaly):
       - Herbaceous / Water / Impervious / Bare soil / Agri / Plowed có GT nDSM > 5m / > 10m.
       - Tự động tách: sát biên Building/Tree (<= 3px: lỗi biên nội suy DSM 20cm vs DTM 1m)
         vs XA biên Building/Tree (> 3px: lỗi sườn dốc/vách đá, lệch năm DSM vs DTM, hoặc sai nhãn CoSIA!).
    2. Nghịch lý tòa nhà phẳng (Zero-Height Building Anomaly):
       - Building nhưng GT nDSM < 1.0m (lệch năm xây/phá dỡ giữa ảnh RGB và DEM, hoặc DTM đẩy lên mái).
    3. Đỉnh gai bất thường & độ cao âm (Extreme nDSM Spikes > 35m / > 50m & DSM < DTM nếu có --raw_dir).
    4. Toàn vẹn ảnh & nhãn (NaN/Inf, shape != 512x512, pixel đen viền RGB==0, ignore=255 > 20%).
    5. Lệch mùa/thời gian chụp theo tỉnh (nếu có --mtd_dir chứa GLOBAL_ALL_MTD/*.gpkg).

  NHÓM B — LỖI SINH RA DO CÔNG THỨC TIỀN XỬ LÝ CỦA CHÚNG TA:
    6. Bão hòa trần D - P2 >= 30m của nhánh RGB + DSM (đo cả toàn mảnh & riêng pixel Building).
    7. Bão hòa trần H_nDSM >= 35m & trần Gradient ||∇H||_2 >= 3.0 m/px (do GSD 20cm to gấp 4x Potsdam).
    8. Truy vết nguyên nhân lỗi Pred nDSM của DSM2DTM theo độ dốc mảnh (DSM_range) & độ phủ cây (nếu có --pred_ndsm_dir).

Cách chạy trên Server (chạy CPU, tốn ~15–25 giây cho toàn bộ 4.023 mảnh):
    python3 scripts/audit_flair_hub_data_quality.py \
      --data_root data/flair_hub_512 \
      --raw_dir /home/work2/datct/datasets/flair_hub_subset \
      --mtd_dir /home/work2/datct/datasets/flair_hub_mtd/data/GLOBAL_ALL_MTD \
      --pred_ndsm_dir data/flair_hub_512_pred_ndsm \
      --out_dir /home/work2/datct/experiments/flair_data_audit
"""

import argparse
import csv
import glob
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.metrics_flair_hub import FLAIR_CLASSES

CLASS_NAMES = [c["name"] for c in FLAIR_CLASSES]
# Nhóm lớp cao (Building=0, Deciduous=9, Coniferous=10, Brushwood=11)
TALL_CLASS_IDS = (0, 9, 10, 11)
# Nhóm lớp bề mặt nền lẽ ra sát 0 m
GROUND_FLAT_IDS = (1, 2, 3, 4, 5, 6, 7)  # Imp, Perv, Bare, Water, Herb, Agri, Plowed


def _binary_dilate_square(mask_bool: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not np.any(mask_bool):
        return mask_bool
    h, w = mask_bool.shape
    k = 2 * radius + 1
    pad = np.pad(mask_bool, ((radius, radius), (radius, radius)), mode="constant", constant_values=False)
    vert = np.zeros((h, w + 2 * radius), dtype=bool)
    for dy in range(k):
        vert |= pad[dy : dy + h, :]
    out = np.zeros((h, w), dtype=bool)
    for dx in range(k):
        out |= vert[:, dx : dx + w]
    return out


def _read_raw_dem_neg_stats(raw_dir: Optional[Path], patch_id: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Nếu có --raw_dir, đọc DEM_ELEV gốc 2 band để đo tỷ lệ pixel DSM < DTM trước khi kẹp 0 và DTM_range."""
    if raw_dir is None:
        return None, None, None
    parts = patch_id.split("_")
    if len(parts) != 3:
        return None, None, None
    dom, zone, rc = parts
    dem_path = raw_dir / f"{dom}_DEM_ELEV" / zone / f"{dom}_DEM_ELEV_{zone}_{rc}.tif"
    if not dem_path.is_file():
        return None, None, None

    try:
        import tifffile

        arr = tifffile.imread(str(dem_path))
    except Exception:
        try:
            import rasterio

            with rasterio.open(dem_path) as src:
                arr = src.read()
        except Exception:
            return None, None, None

    if arr.ndim != 3:
        return None, None, None
    if arr.shape[0] == 2:
        dsm, dtm = arr[0].astype(np.float32), arr[1].astype(np.float32)
    elif arr.shape[2] == 2:
        dsm, dtm = arr[:, :, 0].astype(np.float32), arr[:, :, 1].astype(np.float32)
    else:
        return None, None, None

    diff = dsm - dtm
    neg_lt1_pct = float(np.mean(diff < -1.0) * 100.0)
    neg_lt3_pct = float(np.mean(diff < -3.0) * 100.0)
    dtm_range = float(np.max(dtm) - np.min(dtm))
    return neg_lt1_pct, neg_lt3_pct, dtm_range


def inspect_metadata_dates(mtd_dir: Optional[Path], target_patch_ids: set) -> Dict:
    """Quét tự động thư mục GLOBAL_ALL_MTD/*.gpkg để trích xuất phân bố thời gian/tháng chụp theo tỉnh."""
    if mtd_dir is None or not mtd_dir.is_dir():
        return {}

    summary: Dict = {"gpkg_files_scanned": [], "date_columns_found": {}, "domain_month_distribution": {}}
    gpkg_files = sorted(glob.glob(str(mtd_dir / "*.gpkg")))
    for gf in gpkg_files:
        fname = Path(gf).name
        summary["gpkg_files_scanned"].append(fname)
        try:
            con = sqlite3.connect(gf)
            tables = [
                r[0]
                for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'gpkg_%' AND name NOT LIKE 'rtree_%' AND name NOT LIKE 'sqlite_%'"
                )
            ]
            for tbl in tables:
                cols = [c[1] for c in con.execute(f'PRAGMA table_info("{tbl}")')]
                date_cols = [c for c in cols if any(k in c.lower() for k in ("date", "time", "month", "year", "acq"))]
                if not date_cols or "patch_id" not in cols:
                    continue
                summary["date_columns_found"][f"{fname}:{tbl}"] = date_cols

                # Nếu có cột date kiểu YYYY-MM-DD hoặc YYYY/MM/DD (ưu tiên AERIAL / DEM)
                if any(k in fname.lower() for k in ("aerial", "dem", "all")):
                    col_pick = date_cols[0]
                    dom_months: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
                    for pid, dval in con.execute(f'SELECT patch_id, "{col_pick}" FROM "{tbl}"'):
                        if pid not in target_patch_ids or dval is None:
                            continue
                        dom = pid.split("_")[0]
                        s = str(dval).strip()
                        # Tách YYYY-MM
                        ym = s[:7] if len(s) >= 7 else s
                        dom_months[dom][ym] += 1
                    if dom_months:
                        summary["domain_month_distribution"][f"{fname}:{col_pick}"] = {
                            dom: dict(sorted(mc.items())) for dom, mc in sorted(dom_months.items())
                        }
            con.close()
        except Exception as exc:
            summary["date_columns_found"][f"{fname}:ERROR"] = str(exc)
    return summary


def audit_single_patch(
    split: str,
    stem: str,
    img_path: Path,
    msk_path: Path,
    dsm_path: Path,
    ndsm_path: Path,
    pred_ndsm_path: Optional[Path],
    raw_dir: Optional[Path],
    class_h_stats: Dict[int, dict],
) -> dict:
    rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    msk = np.array(Image.open(msk_path).convert("L"), dtype=np.uint8)
    dsm = np.load(dsm_path).astype(np.float32)
    ndsm = np.load(ndsm_path).astype(np.float32)

    domain = stem.split("_")[0]
    shape_ok = (rgb.shape == (512, 512, 3)) and (msk.shape == (512, 512)) and (dsm.shape == (512, 512)) and (ndsm.shape == (512, 512))
    nan_dsm = int(np.count_nonzero(~np.isfinite(dsm)))
    nan_ndsm = int(np.count_nonzero(~np.isfinite(ndsm)))
    dsm = np.nan_to_num(dsm, nan=0.0, posinf=0.0, neginf=0.0)
    ndsm = np.maximum(np.nan_to_num(ndsm, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    # 1. Toàn vẹn RGB & Ignore
    black_rgb_pct = float(np.mean(np.all(rgb == 0, axis=-1)) * 100.0)
    white_rgb_pct = float(np.mean(np.all(rgb >= 254, axis=-1)) * 100.0)
    ignore_pct = float(np.mean(msk == 255) * 100.0)

    # 2. Thống kê độ cao toàn mảnh & bão hòa công thức tiền xử lý
    p2_dsm = float(np.percentile(dsm, 2.0))
    dsm_rel = dsm - p2_dsm
    dsm_range = float(np.max(dsm) - np.min(dsm))
    ndsm_max = float(np.max(ndsm))
    ndsm_p99 = float(np.percentile(ndsm, 99.0))

    pct_dsm_clip30 = float(np.mean(dsm_rel >= 30.0) * 100.0)
    pct_ndsm_clip35 = float(np.mean(ndsm >= 35.0) * 100.0)
    pct_ndsm_gt50 = float(np.mean(ndsm > 50.0) * 100.0)

    dy, dx = np.gradient(ndsm)
    grad_mag = np.sqrt(dx * dx + dy * dy)
    pct_grad_clip3 = float(np.mean(grad_mag >= 3.0) * 100.0)

    # 3. Đối chiếu độ cao theo lớp nhãn (NHÓM A)
    bld_mask = (msk == 0)
    bld_px = int(np.count_nonzero(bld_mask))
    bld_pct = bld_px / msk.size * 100.0
    if bld_px > 0:
        bld_h = ndsm[bld_mask]
        bld_mean_h = float(np.mean(bld_h))
        bld_med_h = float(np.median(bld_h))
        bld_pct_lt1m = float(np.mean(bld_h < 1.0) * 100.0)
        bld_pct_clip30_dsm = float(np.mean(dsm_rel[bld_mask] >= 30.0) * 100.0)
        bld_edge_grad_clip3 = float(np.mean(grad_mag[bld_mask] >= 3.0) * 100.0)
    else:
        bld_mean_h = bld_med_h = bld_pct_lt1m = bld_pct_clip30_dsm = bld_edge_grad_clip3 = 0.0

    # Vùng gần vật thể cao (Building/Tree giãn 3 px = 60 cm) để phân biệt lỗi biên vs lỗi xa biên
    tall_mask = np.isin(msk, TALL_CLASS_IDS)
    near_tall = _binary_dilate_square(tall_mask, radius=3)
    far_from_tall = ~near_tall

    herb_mask = (msk == 5)
    water_mask = (msk == 4)
    imp_mask = (msk == 1)
    ground_flat_mask = np.isin(msk, GROUND_FLAT_IDS)

    herb_gt5_px = int(np.count_nonzero(herb_mask & (ndsm > 5.0)))
    herb_gt10_px = int(np.count_nonzero(herb_mask & (ndsm > 10.0)))
    herb_gt10_far_px = int(np.count_nonzero(herb_mask & (ndsm > 10.0) & far_from_tall))
    herb_max_h = float(np.max(ndsm[herb_mask])) if np.any(herb_mask) else 0.0

    water_gt3_px = int(np.count_nonzero(water_mask & (ndsm > 3.0)))
    water_gt3_far_px = int(np.count_nonzero(water_mask & (ndsm > 3.0) & far_from_tall))

    imp_gt5_px = int(np.count_nonzero(imp_mask & (ndsm > 5.0)))
    imp_gt10_far_px = int(np.count_nonzero(imp_mask & (ndsm > 10.0) & far_from_tall))

    ground_gt5_total_px = int(np.count_nonzero(ground_flat_mask & (ndsm > 5.0)))
    ground_gt5_near_px = int(np.count_nonzero(ground_flat_mask & (ndsm > 5.0) & near_tall))
    ground_gt5_far_px = int(np.count_nonzero(ground_flat_mask & (ndsm > 5.0) & far_from_tall))
    ground_gt10_far_px = int(np.count_nonzero(ground_flat_mask & (ndsm > 10.0) & far_from_tall))

    tree_pct = float(np.mean(np.isin(msk, (9, 10, 11))) * 100.0)

    # Tích lũy thống kê độ cao theo từng lớp (12 lớp)
    for cid in range(12):
        cm = (msk == cid)
        cnt = int(np.count_nonzero(cm))
        if cnt == 0:
            continue
        vals = ndsm[cm]
        st = class_h_stats[cid]
        st["px"] += cnt
        st["sum_h"] += float(np.sum(vals, dtype=np.float64))
        st["gt3_px"] += int(np.count_nonzero(vals > 3.0))
        st["gt5_px"] += int(np.count_nonzero(vals > 5.0))
        st["gt10_px"] += int(np.count_nonzero(vals > 10.0))
        st["lt1_px"] += int(np.count_nonzero(vals < 1.0))
        st["max_h"] = max(st["max_h"], float(np.max(vals)))

    # 4. (Tùy chọn) Kiểm tra DEM_ELEV gốc (pixel DSM < DTM âm nặng)
    raw_neg1_pct, raw_neg3_pct, raw_dtm_range = _read_raw_dem_neg_stats(raw_dir, stem)

    # 5. (Tùy chọn) Kiểm tra sai số Pred nDSM trên mảnh này
    pred_mae = pred_bias = None
    if pred_ndsm_path is not None and pred_ndsm_path.is_file():
        pn = np.maximum(np.load(pred_ndsm_path).astype(np.float32), 0.0)
        diff_p = pn - ndsm
        pred_mae = round(float(np.mean(np.abs(diff_p))), 3)
        pred_bias = round(float(np.mean(diff_p)), 3)

    # 6. Tự động gắn cờ lỗi & chẩn đoán nguồn gốc
    flags: List[str] = []
    if not shape_ok or nan_dsm > 0 or nan_ndsm > 0:
        flags.append("FILE_OR_NAN_ERR")
    if black_rgb_pct > 1.0:
        flags.append("RGB_BLACK_BORDER")
    if ignore_pct > 20.0:
        flags.append("HIGH_IGNORE_GT20PCT")
    if herb_gt10_far_px >= 250:  # >= 10 m² cỏ cao > 10m ở xa nhà/cây!
        flags.append("SRC_HERB_GT10M_FAR")
    if ground_gt10_far_px >= 500:  # >= 20 m² nền đất cao > 10m ở xa nhà/cây!
        flags.append("SRC_GROUND_GT10M_FAR")
    if water_gt3_far_px >= 100:
        flags.append("SRC_WATER_GT3M_FAR")
    if bld_px >= 500 and bld_pct_lt1m >= 25.0:
        flags.append("SRC_BLD_ZERO_HEIGHT")
    if ndsm_max > 50.0:
        flags.append("SRC_EXTREME_SPIKE_GT50M")
    if bld_px >= 500 and bld_pct_clip30_dsm >= 20.0:
        flags.append("PREP_DSM_CLIP30M_ON_BLD")
    if raw_neg3_pct is not None and raw_neg3_pct >= 1.0:
        flags.append("SRC_RAW_DSM_LT_DTM_3M")

    # Phân loại nguồn gốc chính
    src_flags = [f for f in flags if f.startswith("SRC_")]
    prep_flags = [f for f in flags if f.startswith("PREP_")]
    if src_flags and prep_flags:
        root_cause = "BOTH_SOURCE_AND_PREP"
    elif src_flags:
        root_cause = "SOURCE_DATA_IGN"
    elif prep_flags:
        root_cause = "PREPROCESSING_CLIP"
    elif flags:
        root_cause = "OTHER_INTEGRITY"
    else:
        root_cause = "CLEAN"

    return {
        "split": split,
        "domain": domain,
        "patch_id": stem,
        "root_cause": root_cause,
        "flags": ";".join(flags) if flags else "NONE",
        "dsm_range_m": round(dsm_range, 2),
        "raw_dtm_range_m": round(raw_dtm_range, 2) if raw_dtm_range is not None else "",
        "ndsm_max_m": round(ndsm_max, 2),
        "ndsm_p99_m": round(ndsm_p99, 2),
        "bld_pct": round(bld_pct, 2),
        "tree_pct": round(tree_pct, 2),
        "ignore_pct": round(ignore_pct, 2),
        "black_rgb_pct": round(black_rgb_pct, 2),
        "bld_mean_h_m": round(bld_mean_h, 2),
        "bld_med_h_m": round(bld_med_h, 2),
        "bld_pct_lt1m": round(bld_pct_lt1m, 2),
        "bld_pct_dsm_clip30": round(bld_pct_clip30_dsm, 2),
        "pct_dsm_clip30": round(pct_dsm_clip30, 2),
        "pct_ndsm_clip35": round(pct_ndsm_clip35, 3),
        "pct_ndsm_gt50": round(pct_ndsm_gt50, 4),
        "pct_grad_clip3": round(pct_grad_clip3, 2),
        "herb_max_h_m": round(herb_max_h, 2),
        "herb_gt5_px": herb_gt5_px,
        "herb_gt10_px": herb_gt10_px,
        "herb_gt10_far_px": herb_gt10_far_px,
        "water_gt3_far_px": water_gt3_far_px,
        "imp_gt10_far_px": imp_gt10_far_px,
        "ground_gt5_total_px": ground_gt5_total_px,
        "ground_gt5_near_px": ground_gt5_near_px,
        "ground_gt5_far_px": ground_gt5_far_px,
        "ground_gt10_far_px": ground_gt10_far_px,
        "raw_neg_lt1m_pct": round(raw_neg1_pct, 3) if raw_neg1_pct is not None else "",
        "raw_neg_lt3m_pct": round(raw_neg3_pct, 3) if raw_neg3_pct is not None else "",
        "pred_ndsm_mae_m": pred_mae if pred_mae is not None else "",
        "pred_ndsm_bias_m": pred_bias if pred_bias is not None else "",
    }


def pearson_r(x: List[float], y: List[float]) -> float:
    if len(x) < 3:
        return float("nan")
    ax = np.array(x, dtype=np.float64)
    ay = np.array(y, dtype=np.float64)
    sx, sy = np.std(ax), np.std(ay)
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.corrcoef(ax, ay)[0, 1])


def generate_markdown_report(
    rows: List[dict],
    class_h_stats: Dict[int, dict],
    mtd_summary: Dict,
) -> str:
    n_total = len(rows)
    lines: List[str] = []
    lines.append("# Báo Cáo Kiểm Toán Chất Lượng Dữ Liệu & Tiền Xử Lý FLAIR-HUB (4.023 Mảnh)")
    lines.append("")
    lines.append(f"- **Tổng số mảnh kiểm toán:** `{n_total}` mảnh `512 × 512` (GSD `20 cm/px`).")
    n_clean = sum(1 for r in rows if r["root_cause"] == "CLEAN")
    n_src = sum(1 for r in rows if "SOURCE" in r["root_cause"])
    n_prep = sum(1 for r in rows if "PREP" in r["root_cause"])
    lines.append(f"- **Phân loại nguồn lỗi cấp mảnh:** Sạch hoàn toàn: **{n_clean}** ({100*n_clean/max(n_total,1):.1f}%) | Có cờ lỗi **Dữ liệu gốc IGN**: **{n_src}** ({100*n_src/max(n_total,1):.1f}%) | Có cờ **Bão hòa tiền xử lý (`DSM >= 30m` trên Building)**: **{n_prep}** ({100*n_prep/max(n_total,1):.1f}%).")
    lines.append("")

    # BẢNG 1: TỔNG HỢP THEO 6 TỈNH (DOMAINS)
    lines.append("## 1. Kiểm Toán Theo Từng Tỉnh (Domain) — Xác Định Miền Nào Chuẩn vs Miền Nào Nhiều Lỗi")
    lines.append("")
    lines.append("| Tỉnh (Domain) | Split | Số mảnh | TB DSM_range (m) | Bld <1m (số mảnh) | Herb >10m xa (mảnh) | Ground >10m xa (mảnh) | Spike >50m (mảnh) | DSM clip 30m trên Bld (mảnh) | TB Grad≥3 (%) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    by_dom: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_dom[r["domain"]].append(r)

    for dom in sorted(by_dom.keys()):
        sub = by_dom[dom]
        splits_str = "/".join(sorted({r["split"] for r in sub}))
        mean_rng = float(np.mean([r["dsm_range_m"] for r in sub]))
        c_bld0 = sum(1 for r in sub if "SRC_BLD_ZERO_HEIGHT" in r["flags"])
        c_herb = sum(1 for r in sub if "SRC_HERB_GT10M_FAR" in r["flags"])
        c_gnd = sum(1 for r in sub if "SRC_GROUND_GT10M_FAR" in r["flags"])
        c_spk = sum(1 for r in sub if "SRC_EXTREME_SPIKE_GT50M" in r["flags"])
        c_clip = sum(1 for r in sub if "PREP_DSM_CLIP30M_ON_BLD" in r["flags"])
        mean_grad = float(np.mean([r["pct_grad_clip3"] for r in sub]))
        lines.append(
            f"| **{dom}** | {splits_str} | {len(sub)} | {mean_rng:.1f} | {c_bld0} | **{c_herb}** | "
            f"**{c_gnd}** | {c_spk} | **{c_clip}** | {mean_grad:.2f}% |"
        )
    lines.append("")

    # BẢNG 2: THỐNG KÊ ĐỘ CAO GT nDSM THEO TỪNG LỚP (12 LỚP)
    lines.append("## 2. Thống Kê Độ Cao `GT nDSM` Theo 12 Lớp Nhãn (Phát Hiện Nghịch Lý Nhãn ↔ Độ Cao)")
    lines.append("")
    lines.append("| ID | Tên lớp | Tổng px (M) | Mean nDSM (m) | Max nDSM (m) | % px < 1m | % px > 3m | % px > 5m | % px > 10m |")
    lines.append("| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cid in range(12):
        st = class_h_stats[cid]
        px = max(st["px"], 1)
        lines.append(
            f"| {cid} | {CLASS_NAMES[cid]} | {st['px']/1e6:.2f} | {st['sum_h']/px:.2f} | "
            f"{st['max_h']:.1f} | {100*st['lt1_px']/px:.2f}% | {100*st['gt3_px']/px:.2f}% | "
            f"{100*st['gt5_px']/px:.2f}% | **{100*st['gt10_px']/px:.2f}%** |"
        )
    lines.append("")

    # PHÂN RÃ BIÊN VS XA BIÊN CHO LỖI GROUND > 5m
    tot_g5 = sum(r["ground_gt5_total_px"] for r in rows)
    tot_g5_near = sum(r["ground_gt5_near_px"] for r in rows)
    tot_g5_far = sum(r["ground_gt5_far_px"] for r in rows)
    if tot_g5 > 0:
        lines.append("## 3. Phân Rã Nguyên Nhân Pixel Lớp Nền Có `GT nDSM > 5 m` (Lỗi Biên Nội Suy vs Lỗi Vùng Rộng)")
        lines.append("")
        lines.append(f"- Tổng pixel lớp nền (`Imp/Perv/Bare/Water/Herb/Agri/Plowed`) có `GT nDSM > 5 m`: **`{tot_g5:,}` px** (`{tot_g5*0.04:,.0f} m²`).")
        lines.append(f"  - **Sát biên Building/Tree (`<= 3 px = 60 cm`)** *(lệch độ phân giải DSM 20cm vs DTM 1m / biên nhãn)*: **`{tot_g5_near:,}` px (`{100*tot_g5_near/tot_g5:.1f}%`)**.")
        lines.append(f"  - **Xa biên Building/Tree (`> 3 px`)** *(vách núi dốc / lệch thời điểm DSM–DTM / sai nhãn CoSIA)*: **`{tot_g5_far:,}` px (`{100*tot_g5_far/tot_g5:.1f}%`)**.")
        lines.append("")

    # TƯƠNG QUAN LỖI PRED nDSM VỚI ĐỘ DỐC & RỪNG (NẾU CÓ)
    pred_rows = [r for r in rows if r["pred_ndsm_mae_m"] != ""]
    if pred_rows:
        maes = [float(r["pred_ndsm_mae_m"]) for r in pred_rows]
        rngs = [float(r["dsm_range_m"]) for r in pred_rows]
        trees = [float(r["tree_pct"]) for r in pred_rows]
        blds = [float(r["bld_pct"]) for r in pred_rows]
        lines.append("## 4. Truy Vết Nguyên Nhân Sai Số `Pred nDSM (DSM2DTM)` Theo Đặc Trưng Mảnh")
        lines.append("")
        lines.append(f"- Hệ số tương quan Pearson `r(MAE_Pred_nDSM, DSM_range [độ dốc mảnh])` = **`{pearson_r(maes, rngs):+.4f}`**")
        lines.append(f"- Hệ số tương quan Pearson `r(MAE_Pred_nDSM, Tree% [độ che phủ rừng])` = **`{pearson_r(maes, trees):+.4f}`**")
        lines.append(f"- Hệ số tương quan Pearson `r(MAE_Pred_nDSM, Building%)` = **`{pearson_r(maes, blds):+.4f}`**")
        lines.append("")

    # TOP-15 MẢNH OUTLIER HERBACEOUS / GROUND > 10m XA BIÊN
    top_herb = sorted(rows, key=lambda r: r["herb_gt10_far_px"], reverse=True)[:15]
    lines.append("## 5. Top-15 Mảnh Bị Lỗi Nặng Nhất: `Herbaceous` Có `GT nDSM > 10 m` Ở Xa Nhà/Cây (`> 3 px`)")
    lines.append("")
    lines.append("| # | Patch ID | Split | Herb >10m xa (px) | Diện tích (m²) | Max H trên Herb (m) | DSM_range (m) | Cờ lỗi |")
    lines.append("| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    for idx, r in enumerate(top_herb, 1):
        if r["herb_gt10_far_px"] == 0:
            break
        lines.append(
            f"| {idx} | `{r['patch_id']}` | {r['split']} | **{r['herb_gt10_far_px']:,}** | "
            f"{r['herb_gt10_far_px']*0.04:,.0f} | **{r['herb_max_h_m']:.1f}** | {r['dsm_range_m']:.1f} | `{r['flags']}` |"
        )
    lines.append("")

    # TOP-15 MẢNH TÒA NHÀ PHẲNG (BUILDING < 1m)
    top_bld0 = sorted([r for r in rows if r["bld_pct"] >= 2.0], key=lambda r: r["bld_pct_lt1m"], reverse=True)[:15]
    lines.append("## 6. Top-15 Mảnh `Building` Bị Phẳng Lì (`GT nDSM < 1.0 m`, Trong Các Mảnh Có `Building >= 2%`)")
    lines.append("")
    lines.append("| # | Patch ID | Split | Building (%) | % Bld < 1m | Mean H Bld (m) | Med H Bld (m) | Cờ lỗi |")
    lines.append("| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    for idx, r in enumerate(top_bld0, 1):
        lines.append(
            f"| {idx} | `{r['patch_id']}` | {r['split']} | {r['bld_pct']:.1f}% | **{r['bld_pct_lt1m']:.1f}%** | "
            f"{r['bld_mean_h_m']:.2f} | {r['bld_med_h_m']:.2f} | `{r['flags']}` |"
        )
    lines.append("")

    # METADATA THỜI GIAN CHỤP (NẾU CÓ)
    if mtd_summary.get("domain_month_distribution"):
        lines.append("## 7. Phân Bố Thời Gian / Mùa Chụp Theo Tỉnh (Từ `GLOBAL_ALL_MTD/*.gpkg`)")
        lines.append("")
        for src_col, dom_map in mtd_summary["domain_month_distribution"].items():
            lines.append(f"### Nguồn: `{src_col}`")
            lines.append("| Tỉnh (Domain) | Phân bố năm-tháng chụp (số mảnh) |")
            lines.append("| :--- | :--- |")
            for dom, mc in dom_map.items():
                dist_str = ", ".join(f"`{k}`: {v}" for k, v in mc.items())
                lines.append(f"| **{dom}** | {dist_str} |")
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kiểm toán toàn diện lỗi dữ liệu đầu vào & tiền xử lý trên toàn bộ 4.023 mảnh FLAIR-HUB."
    )
    parser.add_argument("--data_root", type=str, default="data/flair_hub_512")
    parser.add_argument("--raw_dir", type=str, default=None, help="Tùy chọn: flair_hub_subset gốc để đo pixel DSM < DTM")
    parser.add_argument("--mtd_dir", type=str, default=None, help="Tùy chọn: GLOBAL_ALL_MTD để thống kê ngày/mùa chụp")
    parser.add_argument("--pred_ndsm_dir", type=str, default=None, help="Tùy chọn: thư mục Pred nDSM để đo tương quan lỗi")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--out_dir", type=str, default="/home/work2/datct/experiments/flair_data_audit")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    raw_dir = Path(args.raw_dir) if (args.raw_dir and Path(args.raw_dir).is_dir()) else None
    mtd_dir = Path(args.mtd_dir) if (args.mtd_dir and Path(args.mtd_dir).is_dir()) else None
    pred_root = Path(args.pred_ndsm_dir) if (args.pred_ndsm_dir and Path(args.pred_ndsm_dir).is_dir()) else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    class_h_stats: Dict[int, dict] = {
        cid: {"px": 0, "sum_h": 0.0, "gt3_px": 0, "gt5_px": 0, "gt10_px": 0, "lt1_px": 0, "max_h": 0.0}
        for cid in range(12)
    }

    rows: List[dict] = []
    all_pids = set()

    for sp in args.splits:
        img_dir = data_root / sp / "images"
        msk_dir = data_root / sp / "masks"
        dsm_dir = data_root / sp / "dsm"
        ndsm_dir = data_root / sp / "ndsm"
        if not msk_dir.is_dir():
            print(f"[SKIP] Không tìm thấy {msk_dir}")
            continue

        pred_sp_dir = None
        if pred_root is not None:
            cand = pred_root / sp / "ndsm"
            pred_sp_dir = cand if cand.is_dir() else pred_root

        stems = [p.stem for p in sorted(msk_dir.glob("*.png"))]
        for stem in tqdm(stems, desc=f"Audit FLAIR [{sp}]"):
            all_pids.add(stem)
            img_p = img_dir / f"{stem}.jpg"
            if not img_p.is_file():
                img_p = img_dir / f"{stem}.png"
            pred_p = (pred_sp_dir / f"{stem}.npy") if pred_sp_dir is not None else None
            rec = audit_single_patch(
                split=sp,
                stem=stem,
                img_path=img_p,
                msk_path=msk_dir / f"{stem}.png",
                dsm_path=dsm_dir / f"{stem}.npy",
                ndsm_path=ndsm_dir / f"{stem}.npy",
                pred_ndsm_path=pred_p,
                raw_dir=raw_dir,
                class_h_stats=class_h_stats,
            )
            rows.append(rec)

    mtd_summary = inspect_metadata_dates(mtd_dir, all_pids)
    md_text = generate_markdown_report(rows, class_h_stats, mtd_summary)

    md_path = out_dir / "flair_data_audit_report.md"
    csv_path = out_dir / "flair_data_audit_per_patch.csv"
    json_path = out_dir / "flair_data_audit_summary.json"

    md_path.write_text(md_text, encoding="utf-8")
    if rows:
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_patches": len(rows),
                "class_height_stats": {CLASS_NAMES[k]: v for k, v in class_h_stats.items()},
                "metadata_dates": mtd_summary,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\n[DONE] Đã kiểm toán {len(rows)} mảnh FLAIR-HUB tại: {out_dir}")
    print(f"  - Markdown Report : {md_path}")
    print(f"  - Per-Patch CSV   : {csv_path}")
    print(f"  - JSON Summary    : {json_path}")


if __name__ == "__main__":
    main()
