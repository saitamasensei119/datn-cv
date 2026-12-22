"""
Script tiền xử lý & tạo bộ đệm đồng bộ cho bộ dữ liệu FLAIR-HUB Subset (4.023 mảnh 512x512)
ra cấu trúc thư mục phẳng giống hệt ISPRS Potsdam (`data/flair_hub_512/`):

    data/flair_hub_512/
    ├── cache_manifest.json
    ├── train/ (2.196 mảnh: D004, D006, D020, D063)
    │   ├── images/<patch_id>.jpg   # 3 kênh RGB đầu (uint8, quality=96, subsampling=0)
    │   ├── masks/<patch_id>.png    # Nhãn 12 lớp chuẩn FLAIR {0..11} + 255 (ignore_index)
    │   ├── dsm/<patch_id>.npy      # Cao độ bề mặt số DSM gốc (float32, 512x512, band[0])
    │   └── ndsm/<patch_id>.npy     # Chiều cao vật thể chuẩn hóa nDSM = max(DSM - DTM, 0.0) (float32)
    ├── val/   (596 mảnh: D004, D006, D020, D063)
    └── test/  (1.231 mảnh: D012, D083 — 100% Cross-Domain chưa từng thấy khi train)

Ánh xạ chuẩn 12 lớp FLAIR (IGN, NeurIPS) từ 19 lớp gốc AERIAL_LABEL-COSIA (0-indexed):
    0  (building)     -> 0 : Building
    3  (impervious)   -> 1 : Impervious surface
    4  (pervious)     -> 2 : Pervious surface
    5  (bare_soil)    -> 3 : Bare soil
    6  (water)        -> 4 : Water
    8  (herbaceous)   -> 5 : Herbaceous vegetation
    9  (agricultural) -> 6 : Agricultural land
    10 (plowed)       -> 7 : Plowed land
    11 (vineyard)     -> 8 : Vineyard
    12 (deciduous)    -> 9 : Deciduous trees
    13 (coniferous)   -> 10: Coniferous trees
    14 (brushwood)    -> 11: Brushwood
    1,2,7,15,16,17,18 -> 255 (ignore_index: greenhouse, pool, snow, clear_cut, ligneous, mixed, undef)
"""

import argparse
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

# Bảng ánh xạ 19 lớp gốc CoSIA (0..18) -> 12 lớp chuẩn FLAIR (0..11) + ignore_index=255
COSIA19_TO_FLAIR12_MAP: Dict[int, int] = {
    0: 0,   # building
    3: 1,   # impervious surface
    4: 2,   # pervious surface
    5: 3,   # bare soil
    6: 4,   # water
    8: 5,   # herbaceous vegetation
    9: 6,   # agricultural land
    10: 7,  # plowed land
    11: 8,  # vineyard
    12: 9,  # deciduous
    13: 10, # coniferous
    14: 11, # brushwood
}

FLAIR12_NAMES: List[str] = [
    "Building",
    "Impervious surface",
    "Pervious surface",
    "Bare soil",
    "Water",
    "Herbaceous",
    "Agricultural land",
    "Plowed land",
    "Vineyard",
    "Deciduous",
    "Coniferous",
    "Brushwood",
]

# LUT 256 phần tử để ánh xạ mặt nạ trong thời gian O(1) bằng NumPy
_COSIA_TO_FLAIR12_LUT = np.full(256, 255, dtype=np.uint8)
for _orig_id, _new_id in COSIA19_TO_FLAIR12_MAP.items():
    _COSIA_TO_FLAIR12_LUT[_orig_id] = _new_id


_READ_TIF = None
_TIF_BACKEND = None


def _get_tif_reader():
    """Lazy-load trình đọc GeoTIFF (ưu tiên tifffile, fallback sang rasterio) chỉ khi cần đọc file .tif."""
    global _READ_TIF, _TIF_BACKEND
    if _READ_TIF is not None:
        return _READ_TIF, _TIF_BACKEND

    try:
        import tifffile

        def _read_tif(path: Path) -> np.ndarray:
            return tifffile.imread(str(path))

        _READ_TIF, _TIF_BACKEND = _read_tif, "tifffile"
        return _READ_TIF, _TIF_BACKEND
    except ImportError:
        pass

    try:
        import rasterio

        def _read_tif(path: Path) -> np.ndarray:
            with rasterio.open(path) as src:
                return src.read()

        _READ_TIF, _TIF_BACKEND = _read_tif, "rasterio"
        return _READ_TIF, _TIF_BACKEND
    except ImportError as exc:
        raise ImportError(
            "Cần cài đặt 'tifffile' hoặc 'rasterio' để đọc file GeoTIFF FLAIR-HUB "
            "(ví dụ: pip install tifffile)."
        ) from exc


def resolve_raw_flair_dir(project_root: Path, user_raw_dir: Optional[str] = None) -> Path:
    """Tự động dò tìm thư mục flair_hub_subset trên Server hoặc Local."""
    if user_raw_dir:
        p = Path(user_raw_dir)
        if p.exists():
            return p
        raise FileNotFoundError(f"Thư mục --raw_dir không tồn tại: {p}")

    candidates = [
        Path("/home/work2/datct/datasets/flair_hub_subset"),
        Path.home() / "datct" / "datasets" / "flair_hub_subset",
        project_root / "datasets" / "flair_hub_subset",
        project_root / "data" / "flair_hub_subset",
    ]
    for c in candidates:
        if (c / "train_ids.txt").is_file() and (c / "val_ids.txt").is_file() and (c / "test_ids.txt").is_file():
            return c

    raise FileNotFoundError(
        "Không tìm thấy thư mục flair_hub_subset chứa train_ids.txt / val_ids.txt / test_ids.txt. "
        "Hãy truyền --raw_dir /home/work2/datct/datasets/flair_hub_subset"
    )


def _patch_id_to_paths(raw_dir: Path, patch_id: str) -> Tuple[Path, Path, Path]:
    """
    Ánh xạ patch_id (ví dụ 'D004-2021_AA-S1-32_1-13') sang 3 đường dẫn .tif chuẩn FLAIR-HUB:
      - {raw_dir}/{dom}_AERIAL_RGBI/{zone}/{dom}_AERIAL_RGBI_{zone}_{rc}.tif
      - {raw_dir}/{dom}_DEM_ELEV/{zone}/{dom}_DEM_ELEV_{zone}_{rc}.tif
      - {raw_dir}/{dom}_AERIAL_LABEL-COSIA/{zone}/{dom}_AERIAL_LABEL-COSIA_{zone}_{rc}.tif
    """
    parts = patch_id.split("_")
    if len(parts) != 3:
        raise ValueError(f"Định dạng patch_id không hợp lệ (cần dom_zone_rc): {patch_id}")
    dom, zone, rc = parts

    rgb_path = raw_dir / f"{dom}_AERIAL_RGBI" / zone / f"{dom}_AERIAL_RGBI_{zone}_{rc}.tif"
    dem_path = raw_dir / f"{dom}_DEM_ELEV" / zone / f"{dom}_DEM_ELEV_{zone}_{rc}.tif"
    lbl_path = raw_dir / f"{dom}_AERIAL_LABEL-COSIA" / zone / f"{dom}_AERIAL_LABEL-COSIA_{zone}_{rc}.tif"
    return rgb_path, dem_path, lbl_path


def _extract_rgb_hwc(arr: np.ndarray, patch_id: str) -> np.ndarray:
    """Trích xuất 3 kênh đầu (R, G, B) về dạng (H, W, 3) uint8 bất kể file lưu (C,H,W) hay (H,W,C)."""
    if arr.ndim != 3:
        raise ValueError(f"Ảnh RGBI của {patch_id} không phải 3D: shape={arr.shape}")
    if arr.shape[0] in (3, 4) and arr.shape[1] == 512 and arr.shape[2] == 512:
        rgb = np.transpose(arr[:3], (1, 2, 0))
    elif arr.shape[2] in (3, 4) and arr.shape[0] == 512 and arr.shape[1] == 512:
        rgb = arr[:, :, :3]
    else:
        raise ValueError(f"Kích thước RGBI bất thường ở {patch_id}: shape={arr.shape}")
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _extract_dsm_dtm_hw(arr: np.ndarray, patch_id: str) -> Tuple[np.ndarray, np.ndarray]:
    """Trích xuất (DSM, DTM) dạng (512, 512) float32 từ file DEM_ELEV (band[0]=DSM, band[1]=DTM)."""
    if arr.ndim != 3:
        raise ValueError(f"Ảnh DEM_ELEV của {patch_id} không phải 3D: shape={arr.shape}")
    if arr.shape[0] == 2 and arr.shape[1] == 512 and arr.shape[2] == 512:
        dsm = arr[0].astype(np.float32)
        dtm = arr[1].astype(np.float32)
    elif arr.shape[2] == 2 and arr.shape[0] == 512 and arr.shape[1] == 512:
        dsm = arr[:, :, 0].astype(np.float32)
        dtm = arr[:, :, 1].astype(np.float32)
    else:
        raise ValueError(f"Kích thước DEM_ELEV bất thường ở {patch_id}: shape={arr.shape}")
    return dsm, dtm


def _clean_elevation_patch(elev: np.ndarray) -> Tuple[np.ndarray, int]:
    """Xử lý điểm khuyết NaN/Inf/nodata nếu có (dự phòng an toàn tuyệt đối)."""
    invalid = ~np.isfinite(elev) | (elev < -100.0) | (elev > 6000.0)
    n_invalid = int(np.count_nonzero(invalid))
    if n_invalid == 0:
        return elev, 0
    if n_invalid == elev.size:
        return np.zeros_like(elev, dtype=np.float32), n_invalid
    clean = elev.copy()
    try:
        from scipy.ndimage import distance_transform_edt

        ind = distance_transform_edt(invalid, return_distances=False, return_indices=True)
        clean = clean[tuple(ind)]
    except Exception:
        clean[invalid] = float(np.median(clean[~invalid]))
    return clean.astype(np.float32), n_invalid


def _extract_mask_flair12(arr: np.ndarray, patch_id: str) -> np.ndarray:
    """Chuyển mặt nạ nhãn CoSIA gốc (0..18) sang 12 lớp chuẩn FLAIR (0..11) + ignore_index=255."""
    lbl = np.squeeze(arr)
    if lbl.shape != (512, 512):
        raise ValueError(f"Kích thước Label bất thường ở {patch_id}: shape={arr.shape}")
    return _COSIA_TO_FLAIR12_LUT[lbl.astype(np.uint8)]


def _process_one_patch(args_tuple: Tuple[str, str, Path, Path]) -> Dict:
    patch_id, split_name, raw_dir, out_dir = args_tuple
    read_tif, _ = _get_tif_reader()
    rgb_path, dem_path, lbl_path = _patch_id_to_paths(raw_dir, patch_id)

    for p in (rgb_path, dem_path, lbl_path):
        if not p.is_file():
            raise FileNotFoundError(f"Thiếu file nguồn cho {patch_id}: {p}")

    # 1. Đọc & lưu ảnh RGB 3 kênh đầu (.jpg quality=96, subsampling=0 giống Potsdam)
    rgb_raw = read_tif(rgb_path)
    rgb_hwc = _extract_rgb_hwc(rgb_raw, patch_id)
    Image.fromarray(rgb_hwc, mode="RGB").save(
        out_dir / split_name / "images" / f"{patch_id}.jpg",
        format="JPEG",
        quality=96,
        subsampling=0,
    )

    # 2. Đọc & ánh xạ mặt nạ 12 lớp chuẩn FLAIR (.png 1 kênh uint8)
    lbl_raw = read_tif(lbl_path)
    mask_12 = _extract_mask_flair12(lbl_raw, patch_id)
    Image.fromarray(mask_12, mode="L").save(
        out_dir / split_name / "masks" / f"{patch_id}.png",
        format="PNG",
        compress_level=3,
    )

    # 3. Đọc DEM_ELEV -> tách DSM (band[0]) & tính nDSM = max(DSM - DTM, 0.0) -> lưu .npy float32
    dem_raw = read_tif(dem_path)
    dsm_raw, dtm_raw = _extract_dsm_dtm_hw(dem_raw, patch_id)
    dsm_clean, n_inv_dsm = _clean_elevation_patch(dsm_raw)
    dtm_clean, n_inv_dtm = _clean_elevation_patch(dtm_raw)

    ndsm_raw = dsm_clean - dtm_clean
    neg_px = int(np.count_nonzero(ndsm_raw < 0.0))
    ndsm_clean = np.maximum(ndsm_raw, 0.0).astype(np.float32)

    np.save(out_dir / split_name / "dsm" / f"{patch_id}.npy", dsm_clean.astype(np.float32))
    np.save(out_dir / split_name / "ndsm" / f"{patch_id}.npy", ndsm_clean)

    # Thống kê nhanh pixel theo lớp & độ cao
    valid_mask = mask_12 != 255
    class_counts = np.bincount(mask_12[valid_mask], minlength=12)[:12].astype(np.int64)
    ignore_px = int(np.count_nonzero(~valid_mask))

    return {
        "patch_id": patch_id,
        "domain": patch_id.split("_")[0],
        "class_counts": class_counts,
        "ignore_px": ignore_px,
        "invalid_elev_px": n_inv_dsm + n_inv_dtm,
        "neg_ndsm_px": neg_px,
        "dsm_min": float(dsm_clean.min()),
        "dsm_max": float(dsm_clean.max()),
        "dtm_std": float(dtm_clean.std()),
        "ndsm_max": float(ndsm_clean.max()),
        "ndsm_p99": float(np.percentile(ndsm_clean, 99.0)),
    }


def _read_split_ids(raw_dir: Path) -> Dict[str, List[str]]:
    splits: Dict[str, List[str]] = {}
    for sp, fname in [("train", "train_ids.txt"), ("val", "val_ids.txt"), ("test", "test_ids.txt")]:
        fp = raw_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Không tìm thấy file danh sách split: {fp}")
        with open(fp, "r", encoding="utf-8") as f:
            ids = [line.strip() for line in f if line.strip()]
        splits[sp] = ids
    return splits


def is_flair_cache_ready(out_dir: Path, expected_counts: Optional[Dict[str, int]] = None) -> bool:
    """Kiểm tra nhanh xem bộ đệm data/flair_hub_512 đã đủ toàn bộ 4 thư mục con cho cả 3 split chưa."""
    manifest_path = out_dir / "cache_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception:
        return False

    if manifest.get("num_classes") != 12 or manifest.get("schema") != "FLAIR12_IGN_OFFICIAL":
        return False

    ref_counts = expected_counts or manifest.get("split_counts", {})
    if not ref_counts:
        return False

    for sp in ("train", "val", "test"):
        exp_n = int(ref_counts.get(sp, 0))
        if exp_n <= 0:
            return False
        if len(list((out_dir / sp / "images").glob("*.jpg"))) != exp_n:
            return False
        if len(list((out_dir / sp / "masks").glob("*.png"))) != exp_n:
            return False
        if len(list((out_dir / sp / "dsm").glob("*.npy"))) != exp_n:
            return False
        if len(list((out_dir / sp / "ndsm").glob("*.npy"))) != exp_n:
            return False
    return True


def prepare_flair_hub_cache(
    raw_dir: Path,
    out_dir: Path,
    num_threads: int = 8,
    force: bool = False,
) -> Path:
    """
    Chuyển toàn bộ 4.023 mảnh FLAIR-HUB (.tif) sang bộ đệm phẳng data/flair_hub_512/
    gồm images/*.jpg, masks/*.png (12 lớp + 255), dsm/*.npy và ndsm/*.npy.
    """
    splits = _read_split_ids(raw_dir)
    expected_counts = {sp: len(ids) for sp, ids in splits.items()}

    if not force and is_flair_cache_ready(out_dir, expected_counts=expected_counts):
        print(
            f"[CACHE READY] Bộ đệm FLAIR-HUB 12 lớp đã sẵn sàng tại {out_dir} "
            f"(Train: {expected_counts['train']} | Val: {expected_counts['val']} | Test: {expected_counts['test']})"
        )
        return out_dir

    if force and out_dir.exists():
        print(f"[CLEAN] --force được bật: đang dọn sạch thư mục đệm cũ {out_dir}...")
        shutil.rmtree(out_dir)

    _, tif_backend = _get_tif_reader()
    t0 = time.perf_counter()
    print("=" * 86)
    print(f"TIỀN XỬ LÝ BỘ ĐỆM FLAIR-HUB -> {out_dir}")
    print(f"- Nguồn dữ liệu  : {raw_dir}")
    print(f"- Thư viện GeoTIFF: {tif_backend} | Luồng xử lý: {num_threads}")
    print(
        f"- Số mảnh dự kiến: Train={expected_counts['train']} | "
        f"Val={expected_counts['val']} | Test={expected_counts['test']} "
        f"(Tổng={sum(expected_counts.values())})"
    )
    print("=" * 86)

    manifest = {
        "schema": "FLAIR12_IGN_OFFICIAL",
        "num_classes": 12,
        "ignore_index": 255,
        "cosia19_to_flair12": COSIA19_TO_FLAIR12_MAP,
        "class_names": FLAIR12_NAMES,
        "raw_dir": str(raw_dir),
        "split_counts": expected_counts,
        "splits": {},
    }

    for sp in ("train", "val", "test"):
        for sub in ("images", "masks", "dsm", "ndsm"):
            (out_dir / sp / sub).mkdir(parents=True, exist_ok=True)

        ids = splits[sp]
        tasks = [(pid, sp, raw_dir, out_dir) for pid in ids]
        tot_class_counts = np.zeros(12, dtype=np.int64)
        tot_ignore_px = 0
        tot_invalid_elev_px = 0
        tot_neg_ndsm_px = 0
        dsm_min_all = float("inf")
        dsm_max_all = float("-inf")
        ndsm_max_all = float("-inf")
        ndsm_p99_list: List[float] = []
        dtm_std_list: List[float] = []
        dom_counter: Counter = Counter()

        with ThreadPoolExecutor(max_workers=num_threads) as ex:
            results = list(
                tqdm(
                    ex.map(_process_one_patch, tasks),
                    total=len(tasks),
                    desc=f"[FLAIR-CACHE] {sp:<5} ({len(tasks)} patches)",
                )
            )

        for r in results:
            tot_class_counts += r["class_counts"]
            tot_ignore_px += r["ignore_px"]
            tot_invalid_elev_px += r["invalid_elev_px"]
            tot_neg_ndsm_px += r["neg_ndsm_px"]
            dsm_min_all = min(dsm_min_all, r["dsm_min"])
            dsm_max_all = max(dsm_max_all, r["dsm_max"])
            ndsm_max_all = max(ndsm_max_all, r["ndsm_max"])
            ndsm_p99_list.append(r["ndsm_p99"])
            dtm_std_list.append(r["dtm_std"])
            dom_counter[r["domain"]] += 1

        tot_px = int(tot_class_counts.sum()) + tot_ignore_px
        valid_px = int(tot_class_counts.sum())
        class_pct = {
            FLAIR12_NAMES[i]: round(100.0 * float(tot_class_counts[i]) / max(valid_px, 1), 3)
            for i in range(12)
        }
        manifest["splits"][sp] = {
            "num_patches": len(ids),
            "domains": dict(sorted(dom_counter.items())),
            "dsm_range_m": [round(dsm_min_all, 2), round(dsm_max_all, 2)],
            "mean_dtm_std_m": round(float(np.mean(dtm_std_list)), 2) if dtm_std_list else 0.0,
            "ndsm_max_m": round(ndsm_max_all, 2),
            "ndsm_mean_p99_m": round(float(np.mean(ndsm_p99_list)), 2) if ndsm_p99_list else 0.0,
            "neg_ndsm_clamped_pct": round(100.0 * tot_neg_ndsm_px / max(tot_px, 1), 3),
            "invalid_elev_px_filled": tot_invalid_elev_px,
            "ignore_px_pct": round(100.0 * tot_ignore_px / max(tot_px, 1), 3),
            "class_pixel_counts": tot_class_counts.tolist(),
            "class_pixel_pct_valid": class_pct,
        }

        print(
            f"  -> [{sp:<5}] {len(ids):4d} patches | Domains: {dict(sorted(dom_counter.items()))} | "
            f"DSM: [{dsm_min_all:.1f}, {dsm_max_all:.1f}]m | Mean DTM_std: {np.mean(dtm_std_list):.2f}m | "
            f"nDSM max: {ndsm_max_all:.1f}m (clamped <0: {100.0 * tot_neg_ndsm_px / max(tot_px, 1):.2f}%) | "
            f"Ignore: {100.0 * tot_ignore_px / max(tot_px, 1):.2f}%"
        )

    manifest_path = out_dir / "cache_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    dt = time.perf_counter() - t0
    print("=" * 86)
    print(f"[DONE] Hoàn tất tạo bộ đệm data/flair_hub_512 trong {dt:.1f}s -> {manifest_path}")
    print("=" * 86)
    return out_dir


def main():
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Tiền xử lý bộ FLAIR-HUB Subset (4.023 mảnh 512x512) ra data/flair_hub_512/ giống Potsdam"
    )
    parser.add_argument(
        "--raw_dir",
        type=str,
        default=None,
        help="Thư mục gốc FLAIR-HUB subset (mặc định tự tìm /home/work2/datct/datasets/flair_hub_subset)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(project_root / "data" / "flair_hub_512"),
        help="Thư mục đệm đầu ra (mặc định: data/flair_hub_512)",
    )
    parser.add_argument("--num_threads", type=int, default=8, help="Số luồng xử lý song song")
    parser.add_argument("--force", action="store_true", help="Xóa và tạo lại toàn bộ bộ đệm từ đầu")
    args = parser.parse_args()

    raw_dir = resolve_raw_flair_dir(project_root, args.raw_dir)
    prepare_flair_hub_cache(
        raw_dir=raw_dir,
        out_dir=Path(args.out_dir),
        num_threads=args.num_threads,
        force=args.force,
    )


if __name__ == "__main__":
    main()
