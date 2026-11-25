"""
Script cắt sẵn 5.472 mảnh độ cao DSM 512x512 (2.592 Train / 864 Val / 2.016 Test)
từ toàn bộ 38 bình đồ ISPRS Potsdam (6000x6000) ra thư mục đệm trên Server GPU
(/home/work2/datct/data/potsdam_512/{train,val,test}/dsm/*.npy).

Tuân thủ 100% quy chuẩn tại Mục 1 của MOC_THUC_NGHIEM_BASELINE_RGB.md và PLAN_UNET_R34_RGB_DSM.md:
- Cấu hình chia tập mặc định: configs/potsdam_38tiles_split.json (18 Train / 6 Val / 14 Test)
- Hỗ trợ tự động đồng bộ danh sách 18/6/14 với thư mục rasters/{train,val,test} của mô hình DSM2DTM trên Server
- Lưới tọa độ 12x12 = 144 mảnh/bình đồ:
  grid_offsets = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488]
- Tự động tìm file dsm_potsdam_<RR>_<CC>.tif trong datasets/potsdam_dataset/potsdam/rasters
  (bất kể file nằm ở thư mục dsm/ chung hay trong train/dsm, val/dsm, test/dsm).
- Tự động nội suy lấp đầy điểm khuyết (NaN / nodata) và đồng bộ kích thước 6000x6000 với ảnh RGB.
- Tự động dọn sạch thư mục dsm/ cũ khi chuyển từ cấu hình 12 tấm lên 38 tấm.
- Lưu mảnh DSM dạng .npy (float32, 512x512) không suy hao, khớp 1-1 tên file với images/*.jpg và masks/*.png.
"""

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from scripts.prepare_potsdam_cache_server import maybe_sync_splits_from_server_rasters

Image.MAX_IMAGE_PIXELS = None


def tile_id_to_dsm_code(tile_id: str) -> str:
    """
    Chuyển mã bình đồ '2_11', '6_8' sang mã 2 chữ số chuẩn ISPRS DSM '02_11', '06_08'.
    """
    parts = tile_id.split("_")
    return f"{int(parts[0]):02d}_{int(parts[1]):02d}"


def resolve_dsm_search_roots(project_root: Path, user_dsm_dir: Optional[str] = None) -> List[Path]:
    """
    Trả về danh sách các thư mục gốc tiềm năng chứa dữ liệu DSM trên Server (/home/work2/datct) hoặc Local.
    """
    roots: List[Path] = []
    if user_dsm_dir:
        p = Path(user_dsm_dir)
        if p.exists():
            roots.append(p)

    candidates = [
        project_root / "datasets" / "potsdam_dataset" / "potsdam" / "rasters",
        project_root / "datasets" / "potsdam_dataset",
        project_root / "datasets" / "Potsdam" / "DSM",
        project_root / "datasets" / "Potsdam",
        project_root / "Potsdam" / "DSM",
        project_root / "Potsdam",
        Path("/home/work2/datct/datasets/potsdam_dataset/potsdam/rasters"),
        Path("/home/work2/datct/datasets/potsdam_dataset"),
        Path.home() / "datct" / "datasets" / "potsdam_dataset" / "potsdam" / "rasters",
        Path.home() / "datct" / "datasets" / "potsdam_dataset",
        Path.home() / "hailm" / "dsm2dtm" / "datasets" / "potsdam_dataset" / "potsdam" / "rasters",
    ]
    for c in candidates:
        if c.exists() and c not in roots:
            roots.append(c)

    if not roots:
        raise FileNotFoundError(
            "Không tìm thấy thư mục chứa dữ liệu DSM Potsdam. "
            "Hãy truyền --dsm_dir /home/work2/datct/datasets/potsdam_dataset/potsdam/rasters"
        )
    return roots


def find_dsm_tif_for_tile(tile_id: str, search_roots: List[Path]) -> Path:
    """
    Tìm file GeoTIFF DSM đầy đủ (6000x6000) tương ứng với tile_id (ví dụ '2_11' -> 'dsm_potsdam_02_11.tif').
    Quét qua cả rasters/dsm/, rasters/{train,val,test}/dsm/ và các thư mục con (bỏ qua thư mục mảnh nhỏ vae_data/patches).
    """
    dsm_code = tile_id_to_dsm_code(tile_id)
    candidate_names = [
        f"dsm_potsdam_{dsm_code}.tif",
        f"dsm_potsdam_{tile_id}.tif",
        f"dsm_potsdam_{dsm_code}_normalized_lastools.tif",
        f"top_potsdam_{tile_id}_dsm.tif",
        f"top_potsdam_{dsm_code}_dsm.tif",
        f"{dsm_code}.tif",
        f"{tile_id}.tif",
    ]

    subfolders = [
        Path("."),
        Path("dsm"),
        Path("train") / "dsm",
        Path("val") / "dsm",
        Path("test") / "dsm",
        Path("potsdam") / "rasters" / "dsm",
        Path("potsdam") / "rasters" / "train" / "dsm",
        Path("potsdam") / "rasters" / "val" / "dsm",
        Path("potsdam") / "rasters" / "test" / "dsm",
        Path("1_DSM"),
    ]

    # 1. Tìm nhanh theo đường dẫn trực tiếp
    for root in search_roots:
        for sub in subfolders:
            folder = root / sub
            if not folder.exists():
                continue
            for name in candidate_names:
                p = folder / name
                if p.is_file():
                    return p

    # 2. Quét đệ quy dự phòng (loại trừ các thư mục chứa mảnh cắt nhỏ như vae_data hoặc patches)
    for root in search_roots:
        for pattern in [f"dsm_potsdam_{dsm_code}.tif", f"dsm_potsdam_{tile_id}.tif"]:
            for p in root.rglob(pattern):
                parts_lower = {part.lower() for part in p.parts}
                if "vae_data" not in parts_lower and "patches" not in parts_lower:
                    return p

    searched_str = ", ".join(str(r) for r in search_roots)
    raise FileNotFoundError(
        f"Không tìm thấy file DSM cho bình đồ tile_id='{tile_id}' (mã DSM='{dsm_code}') "
        f"trong các thư mục: {searched_str}"
    )


def load_and_clean_full_dsm(dsm_path: Path, target_hw: tuple[int, int] = (6000, 6000)) -> np.ndarray:
    """
    Đọc bình đồ DSM gốc (float32), xử lý điểm khuyết (NaN / Inf / nodata) bằng nội suy lân cận gần nhất
    và đảm bảo kích thước khớp chính xác (6000, 6000) với ảnh trực giao RGB.
    """
    nodata_val = None
    dsm_arr = None

    try:
        import rasterio

        with rasterio.open(dsm_path) as src:
            dsm_arr = src.read(1).astype(np.float32)
            nodata_val = src.nodata
    except Exception:
        dsm_arr = np.array(Image.open(dsm_path), dtype=np.float32)

    if dsm_arr.ndim == 3:
        dsm_arr = dsm_arr[:, :, 0].astype(np.float32)

    invalid_mask = ~np.isfinite(dsm_arr) | (dsm_arr < -100.0) | (dsm_arr > 5000.0)
    if nodata_val is not None and np.isfinite(nodata_val):
        invalid_mask |= np.isclose(dsm_arr, float(nodata_val), atol=1e-3)

    if np.any(invalid_mask):
        if np.all(invalid_mask):
            raise ValueError(f"Bình đồ DSM {dsm_path} không có điểm ảnh độ cao hợp lệ nào!")
        try:
            from scipy.ndimage import distance_transform_edt

            ind = distance_transform_edt(invalid_mask, return_distances=False, return_indices=True)
            dsm_arr = dsm_arr[tuple(ind)]
        except Exception:
            valid_median = float(np.median(dsm_arr[~invalid_mask]))
            dsm_arr[invalid_mask] = valid_median

    # Đồng bộ kích thước về đúng (6000, 6000) nếu bình đồ DSM bị thiếu 1 vài pixel biên (ví dụ 03_13, 07_09 có shape 6000x5999)
    th, tw = target_hw
    h, w = dsm_arr.shape
    if (h, w) != (th, tw):
        if 0 <= (th - h) <= 8 and 0 <= (tw - w) <= 8:
            dsm_arr = np.pad(dsm_arr, ((0, th - h), (0, tw - w)), mode="edge").astype(np.float32)
        elif 0 <= (h - th) <= 8 and 0 <= (w - tw) <= 8:
            dsm_arr = dsm_arr[:th, :tw].astype(np.float32)
        else:
            pil_dsm = Image.fromarray(dsm_arr, mode="F").resize((tw, th), resample=Image.BILINEAR)
            dsm_arr = np.array(pil_dsm, dtype=np.float32)

    return dsm_arr


def process_single_tile_dsm(
    tile_id: str,
    split_name: str,
    search_roots: List[Path],
    out_dir: Path,
    grid_offsets: List[int],
    patch_size: int = 512,
    num_threads: int = 8,
) -> Dict:
    """
    Đọc 1 bình đồ DSM 6000x6000 (.tif), cắt thành 144 mảnh 512x512 theo đúng grid_offsets
    và lưu dạng .npy (float32) vào data/potsdam_512/<split>/dsm/.
    """
    dsm_path = find_dsm_tif_for_tile(tile_id, search_roots)
    dsm_out_dir = out_dir / split_name / "dsm"
    dsm_out_dir.mkdir(parents=True, exist_ok=True)

    dsm_full = load_and_clean_full_dsm(dsm_path, target_hw=(6000, 6000))

    dsm_min = float(np.min(dsm_full))
    dsm_max = float(np.max(dsm_full))
    dsm_mean = float(np.mean(dsm_full))
    dsm_std = float(np.std(dsm_full))

    tasks = []
    for row_idx, y0 in enumerate(grid_offsets):
        for col_idx, x0 in enumerate(grid_offsets):
            y1 = y0 + patch_size
            x1 = x0 + patch_size

            patch_name = f"potsdam_{tile_id}_r{row_idx:02d}_c{col_idx:02d}_y{y0:04d}_x{x0:04d}"
            dsm_patch = np.ascontiguousarray(dsm_full[y0:y1, x0:x1], dtype=np.float32)
            dsm_save_path = dsm_out_dir / f"{patch_name}.npy"
            tasks.append((dsm_patch, dsm_save_path))

    def _save_dsm(item):
        dp, dpath = item
        np.save(dpath, dp)

    with ThreadPoolExecutor(max_workers=num_threads) as ex:
        list(ex.map(_save_dsm, tasks))

    return {
        "tile_id": tile_id,
        "dsm_code": tile_id_to_dsm_code(tile_id),
        "dsm_source_path": str(dsm_path),
        "split": split_name,
        "num_patches": len(tasks),
        "elevation_min_m": round(dsm_min, 3),
        "elevation_max_m": round(dsm_max, 3),
        "elevation_mean_m": round(dsm_mean, 3),
        "elevation_std_m": round(dsm_std, 3),
    }


def prepare_dsm_cache(
    config_path: Path,
    out_dir: Path,
    user_dsm_dir: Optional[str] = None,
    num_threads: int = 8,
    force: bool = False,
) -> Path:
    """
    Hàm kiểm tra và cắt đủ 5.472 mảnh DSM (.npy float32) từ 38 bình đồ vào out_dir/{train,val,test}/dsm/.
    """
    project_root = config_path.resolve().parent.parent
    summary_path = out_dir / "dsm_cache_summary.json"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg = maybe_sync_splits_from_server_rasters(cfg, project_root)
    grid_offsets = cfg["grid_offsets"]
    patch_size = cfg["patch_size"]
    splits = cfg["splits"]
    patches_per_tile = len(grid_offsets) ** 2

    exp_train = len(splits["train"]) * patches_per_tile
    exp_val = len(splits["val"]) * patches_per_tile
    exp_test = len(splits["test"]) * patches_per_tile
    exp_total = exp_train + exp_val + exp_test

    if not force and summary_path.exists():
        n_train = len(list((out_dir / "train" / "dsm").glob("*.npy"))) if (out_dir / "train" / "dsm").exists() else 0
        n_val = len(list((out_dir / "val" / "dsm").glob("*.npy"))) if (out_dir / "val" / "dsm").exists() else 0
        n_test = len(list((out_dir / "test" / "dsm").glob("*.npy"))) if (out_dir / "test" / "dsm").exists() else 0
        if n_train == exp_train and n_val == exp_val and n_test == exp_test:
            print(
                f"[DSM CACHE READY] Đã có sẵn đủ {exp_total} mảnh DSM "
                f"({exp_train} Train / {exp_val} Val / {exp_test} Test) tại: {out_dir}"
            )
            return out_dir

    # Dọn sạch thư mục dsm/ cũ khi chuyển từ 12 tấm lên 38 tấm
    for sp in ["train", "val", "test"]:
        target_dsm = out_dir / sp / "dsm"
        if target_dsm.exists():
            shutil.rmtree(target_dsm)
        target_dsm.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    search_roots = resolve_dsm_search_roots(project_root, user_dsm_dir)

    print("=" * 78)
    print(f"CHUẨN BỊ BỘ ĐỆM {exp_total} MẢNH ĐỘ CAO DSM (512x512 FLOAT32) ĐỒNG BỘ VỚI RGB")
    print("=" * 78)
    print(f"- File cấu hình split : {config_path}")
    print(f"- Quy mô chia tập     : {len(splits['train'])} Train ({exp_train}) / {len(splits['val'])} Val ({exp_val}) / {len(splits['test'])} Test ({exp_test})")
    print(f"- Thư mục quét DSM    : {search_roots[0]}")
    print(f"- Thư mục đệm xuất ra : {out_dir}")
    print("-" * 78)

    dsm_summary = {
        "dataset_name": "ISPRS_Potsdam_38Tiles_DSM_512",
        "patch_size": patch_size,
        "grid_offsets": grid_offsets,
        "splits": splits,
        "tiles_dsm_detail": [],
    }

    total_patches = 0
    for split_name in ["train", "val", "test"]:
        tile_list = splits[split_name]
        print(f"\n>>> Đang cắt DSM tập [{split_name.upper()}] ({len(tile_list)} bình đồ: {', '.join(tile_list)})...")
        for idx, tile_id in enumerate(tile_list, 1):
            t_tile = time.time()
            res = process_single_tile_dsm(
                tile_id=tile_id,
                split_name=split_name,
                search_roots=search_roots,
                out_dir=out_dir,
                grid_offsets=grid_offsets,
                patch_size=patch_size,
                num_threads=num_threads,
            )
            dt = time.time() - t_tile
            total_patches += res["num_patches"]
            dsm_summary["tiles_dsm_detail"].append(res)
            print(
                f"  [{idx:02d}/{len(tile_list):02d}] Tile {tile_id} ({Path(res['dsm_source_path']).name}) -> "
                f"{res['num_patches']} mảnh .npy | Cao độ: [{res['elevation_min_m']:.1f}m .. {res['elevation_max_m']:.1f}m] "
                f"(Mean={res['elevation_mean_m']:.1f}m, Std={res['elevation_std_m']:.1f}m) ({dt:.1f}s)"
            )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(dsm_summary, f, indent=2, ensure_ascii=False)

    print("=" * 78)
    print(f"HOÀN TẤT CẮT BỘ ĐỆM DSM: {total_patches} mảnh .npy tại {out_dir} ({time.time() - t0:.1f}s)")
    print("=" * 78)
    return out_dir


def main():
    parser = argparse.ArgumentParser(description="Cắt sẵn 5.472 mảnh DSM 512x512 (38 bình đồ) đồng bộ với bộ đệm RGB")
    project_root = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--config",
        type=str,
        default=str(project_root / "configs" / "potsdam_38tiles_split.json"),
        help="Đường dẫn tới file potsdam_38tiles_split.json",
    )
    parser.add_argument(
        "--dsm_dir",
        type=str,
        default=None,
        help="Thư mục chứa các file dsm_potsdam_<RR>_<CC>.tif (mặc định tự tìm trong datasets/potsdam_dataset)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(project_root / "data" / "potsdam_512"),
        help="Thư mục đệm chứa train/val/test",
    )
    parser.add_argument("--threads", type=int, default=8, help="Số luồng ghi file song song")
    parser.add_argument("--force", action="store_true", help="Cắt đè lại kể cả khi bộ đệm DSM đã tồn tại")
    args = parser.parse_args()

    prepare_dsm_cache(
        config_path=Path(args.config),
        out_dir=Path(args.out_dir),
        user_dsm_dir=args.dsm_dir,
        num_threads=args.threads,
        force=args.force,
    )


if __name__ == "__main__":
    main()
