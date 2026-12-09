"""
Script cắt sẵn 5.472 mảnh chiều cao vật thể chuẩn hóa nDSM 512x512 (2.592 Train / 864 Val / 2.016 Test)
từ toàn bộ 38 bình đồ ISPRS Potsdam (6000x6000) ra thư mục đệm trên Server GPU
(/home/work2/datct/data/potsdam_512/{train,val,test}/ndsm/*.npy).

Tuân thủ 100% quy chuẩn tại Mục 1 của PLAN_UNET_R34_RGB_NDSM.md:
- Cấu hình chia tập mặc định: configs/potsdam_38tiles_split.json (18 Train / 6 Val / 14 Test)
- Hỗ trợ tự động đồng bộ danh sách 18/6/14 với thư mục rasters/{train,val,test} trên Server
- Hỗ trợ cả GT nDSM (ndsm_potsdam_<RR>_<CC>.tif) lẫn Predicted nDSM xuất từ mô hình DSM2DTM (--ndsm_dir)
- Lưới tọa độ 12x12 = 144 mảnh/bình đồ:
  grid_offsets = [0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5488]
- Xử lý lệch biên pixel (ví dụ 6000x5999) bằng đệm lặp biên phải/dưới (mode="edge")
- Làm sạch vật lý: nội suy lấp điểm khuyết (NaN/Inf/nodata) qua distance_transform_edt
  và kẹp ngưỡng dưới vật lý H_nDSM = max(H_nDSM, 0.0 m)
- Lưu mảnh nDSM dạng .npy (float32, 512x512) vào thư mục ndsm/ tách biệt hoàn toàn với dsm/.
"""

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from scripts.prepare_potsdam_cache_server import maybe_sync_splits_from_server_rasters

Image.MAX_IMAGE_PIXELS = None


def tile_id_to_ndsm_code(tile_id: str) -> str:
    """
    Chuyển mã bình đồ '2_11', '6_8' sang mã 2 chữ số chuẩn ISPRS '02_11', '06_08'.
    """
    parts = tile_id.split("_")
    return f"{int(parts[0]):02d}_{int(parts[1]):02d}"


def resolve_ndsm_search_roots(project_root: Path, user_ndsm_dir: Optional[str] = None) -> List[Path]:
    """
    Trả về danh sách các thư mục gốc tiềm năng chứa dữ liệu nDSM (GT nDSM hoặc Predicted nDSM từ DSM2DTM).
    """
    roots: List[Path] = []
    if user_ndsm_dir:
        p = Path(user_ndsm_dir)
        if not p.exists():
            raise FileNotFoundError(f"Thư mục --ndsm_dir không tồn tại: {p}")
        roots.append(p)

    candidates = [
        project_root / "datasets" / "potsdam_dataset" / "potsdam" / "rasters",
        project_root / "datasets" / "potsdam_dataset",
        project_root / "datasets" / "Potsdam" / "nDSM",
        project_root / "datasets" / "Potsdam" / "NDSM",
        project_root / "datasets" / "Potsdam",
        project_root / "Potsdam" / "nDSM",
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
            "Không tìm thấy thư mục chứa dữ liệu nDSM Potsdam. "
            "Hãy truyền --ndsm_dir /home/work2/datct/datasets/potsdam_dataset/potsdam/rasters"
        )
    return roots


def find_ndsm_tif_for_tile(tile_id: str, search_roots: List[Path]) -> Path:
    """
    Tìm file GeoTIFF nDSM đầy đủ (6000x6000) tương ứng với tile_id theo đúng thứ tự ưu tiên Mục 1.1:
      1. ndsm_potsdam_{ndsm_id}.tif / ndsm_potsdam_{tile_id}.tif
      2. dsm_potsdam_{ndsm_id}_pred_ndsm.tif / dsm_potsdam_{ndsm_id}_ndsm.tif
      3. dsm_potsdam_{ndsm_id}_normalized_lastools.tif / {ndsm_id}_pred_ndsm.tif / {ndsm_id}.tif
    Chỉ quét trong các thư mục nDSM (tránh nhận nhầm file DSM/DTM thô).
    """
    ndsm_code = tile_id_to_ndsm_code(tile_id)
    candidate_names = [
        f"ndsm_potsdam_{ndsm_code}.tif",
        f"ndsm_potsdam_{tile_id}.tif",
        f"dsm_potsdam_{ndsm_code}_pred_ndsm.tif",
        f"dsm_potsdam_{tile_id}_pred_ndsm.tif",
        f"dsm_potsdam_{ndsm_code}_ndsm.tif",
        f"dsm_potsdam_{tile_id}_ndsm.tif",
        f"dsm_potsdam_{ndsm_code}_normalized_lastools.tif",
        f"dsm_potsdam_{tile_id}_normalized_lastools.tif",
        f"{ndsm_code}_pred_ndsm.tif",
        f"{tile_id}_pred_ndsm.tif",
        f"top_potsdam_{tile_id}_ndsm.tif",
        f"top_potsdam_{ndsm_code}_ndsm.tif",
        f"{ndsm_code}.tif",
        f"{tile_id}.tif",
    ]

    subfolders = [
        Path("."),
        Path("ndsm"),
        Path("nDSM"),
        Path("NDSM"),
        Path("pred_ndsm"),
        Path("train") / "ndsm",
        Path("val") / "ndsm",
        Path("test") / "ndsm",
        Path("train") / "pred_ndsm",
        Path("val") / "pred_ndsm",
        Path("test") / "pred_ndsm",
        Path("potsdam") / "rasters" / "ndsm",
        Path("potsdam") / "rasters" / "train" / "ndsm",
        Path("potsdam") / "rasters" / "val" / "ndsm",
        Path("potsdam") / "rasters" / "test" / "ndsm",
        Path("1_DSM_normalisation"),
    ]

    # 1. Tìm nhanh theo đường dẫn trực tiếp ưu tiên đúng thứ tự tên file
    for root in search_roots:
        for name in candidate_names:
            for sub in subfolders:
                folder = root / sub
                if not folder.exists():
                    continue
                p = folder / name
                if p.is_file():
                    return p

    # 2. Quét đệ quy dự phòng (chỉ khớp tên có chứa 'ndsm' hoặc 'normalized', loại trừ vae_data / patches)
    rglob_patterns = [
        f"ndsm_potsdam_{ndsm_code}.tif",
        f"ndsm_potsdam_{tile_id}.tif",
        f"dsm_potsdam_{ndsm_code}_pred_ndsm.tif",
        f"dsm_potsdam_{ndsm_code}_ndsm.tif",
        f"dsm_potsdam_{ndsm_code}_normalized_lastools.tif",
        f"{ndsm_code}_pred_ndsm.tif",
    ]
    for root in search_roots:
        for pattern in rglob_patterns:
            for p in root.rglob(pattern):
                parts_lower = {part.lower() for part in p.parts}
                if "vae_data" not in parts_lower and "patches" not in parts_lower:
                    return p

    searched_str = ", ".join(str(r) for r in search_roots)
    raise FileNotFoundError(
        f"Không tìm thấy file nDSM cho bình đồ tile_id='{tile_id}' (mã nDSM='{ndsm_code}') "
        f"trong các thư mục: {searched_str}"
    )


def load_and_clean_full_ndsm(
    ndsm_path: Path,
    target_hw: tuple[int, int] = (6000, 6000),
) -> tuple[np.ndarray, float]:
    """
    Đọc bình đồ nDSM gốc (float32), xử lý điểm khuyết (NaN / Inf / nodata) bằng nội suy
    lân cận gần nhất (distance_transform_edt), đệm lặp biên đồng bộ về đúng (6000, 6000),
    và kẹp ngưỡng dưới vật lý H_nDSM = max(H_nDSM, 0.0 m).

    Trả về:
        (ndsm_arr, neg_clamped_pct): Mảng nDSM sạch (6000, 6000) float32 và tỷ lệ % điểm ảnh âm đã kẹp về 0.0 m.
    """
    nodata_val = None
    ndsm_arr = None

    try:
        import rasterio

        with rasterio.open(ndsm_path) as src:
            ndsm_arr = src.read(1).astype(np.float32)
            nodata_val = src.nodata
    except Exception:
        ndsm_arr = np.array(Image.open(ndsm_path), dtype=np.float32)

    if ndsm_arr.ndim == 3:
        ndsm_arr = ndsm_arr[:, :, 0].astype(np.float32)

    # Phát hiện điểm khuyết/bất thường (cho phép dao động âm nhỏ như [-0.5m, 0m] trước khi kẹp ngưỡng, loại sentinel như -9999)
    invalid_mask = ~np.isfinite(ndsm_arr) | (ndsm_arr < -50.0) | (ndsm_arr > 500.0)
    if nodata_val is not None and np.isfinite(nodata_val):
        invalid_mask |= np.isclose(ndsm_arr, float(nodata_val), atol=1e-3)

    if np.any(invalid_mask):
        if np.all(invalid_mask):
            raise ValueError(f"Bình đồ nDSM {ndsm_path} không có điểm ảnh độ cao hợp lệ nào!")
        try:
            from scipy.ndimage import distance_transform_edt

            ind = distance_transform_edt(invalid_mask, return_distances=False, return_indices=True)
            ndsm_arr = ndsm_arr[tuple(ind)]
        except Exception:
            valid_median = float(np.median(ndsm_arr[~invalid_mask]))
            ndsm_arr[invalid_mask] = valid_median

    # Đồng bộ kích thước về đúng (6000, 6000) nếu bình đồ nDSM thiếu vài pixel biên (ví dụ 03_13, 07_09 có shape 6000x5999)
    th, tw = target_hw
    h, w = ndsm_arr.shape
    if (h, w) != (th, tw):
        if 0 <= (th - h) <= 8 and 0 <= (tw - w) <= 8:
            ndsm_arr = np.pad(ndsm_arr, ((0, th - h), (0, tw - w)), mode="edge").astype(np.float32)
        elif 0 <= (h - th) <= 8 and 0 <= (w - tw) <= 8:
            ndsm_arr = ndsm_arr[:th, :tw].astype(np.float32)
        else:
            pil_ndsm = Image.fromarray(ndsm_arr, mode="F").resize((tw, th), resample=Image.BILINEAR)
            ndsm_arr = np.array(pil_ndsm, dtype=np.float32)

    # Kẹp ngưỡng dưới vật lý H_nDSM = max(H_nDSM, 0.0 m) để khử dao động âm nhỏ trên mặt đường phẳng
    neg_clamped_pct = float(np.mean(ndsm_arr < 0.0) * 100.0)
    ndsm_arr = np.maximum(ndsm_arr, 0.0).astype(np.float32)

    return ndsm_arr, neg_clamped_pct


def process_single_tile_ndsm(
    tile_id: str,
    split_name: str,
    search_roots: List[Path],
    out_dir: Path,
    grid_offsets: List[int],
    patch_size: int = 512,
    num_threads: int = 8,
) -> Dict:
    """
    Đọc 1 bình đồ nDSM 6000x6000 (.tif), làm sạch vật lý, cắt thành 144 mảnh 512x512
    theo đúng grid_offsets và lưu dạng .npy (float32) vào data/potsdam_512/<split>/ndsm/.
    """
    ndsm_path = find_ndsm_tif_for_tile(tile_id, search_roots)
    ndsm_out_dir = out_dir / split_name / "ndsm"
    ndsm_out_dir.mkdir(parents=True, exist_ok=True)

    ndsm_full, neg_clamped_pct = load_and_clean_full_ndsm(ndsm_path, target_hw=(6000, 6000))

    h_min = float(np.min(ndsm_full))
    h_max = float(np.max(ndsm_full))
    h_mean = float(np.mean(ndsm_full))
    h_std = float(np.std(ndsm_full))
    h_p95 = float(np.percentile(ndsm_full, 95.0))

    tasks = []
    for row_idx, y0 in enumerate(grid_offsets):
        for col_idx, x0 in enumerate(grid_offsets):
            y1 = y0 + patch_size
            x1 = x0 + patch_size

            patch_name = f"potsdam_{tile_id}_r{row_idx:02d}_c{col_idx:02d}_y{y0:04d}_x{x0:04d}"
            ndsm_patch = np.ascontiguousarray(ndsm_full[y0:y1, x0:x1], dtype=np.float32)
            ndsm_save_path = ndsm_out_dir / f"{patch_name}.npy"
            tasks.append((ndsm_patch, ndsm_save_path))

    def _save_ndsm(item):
        np_patch, save_path = item
        np.save(save_path, np_patch)

    with ThreadPoolExecutor(max_workers=num_threads) as ex:
        list(ex.map(_save_ndsm, tasks))

    return {
        "tile_id": tile_id,
        "ndsm_code": tile_id_to_ndsm_code(tile_id),
        "ndsm_source_path": str(ndsm_path),
        "split": split_name,
        "num_patches": len(tasks),
        "height_min_m": round(h_min, 3),
        "height_max_m": round(h_max, 3),
        "height_mean_m": round(h_mean, 3),
        "height_std_m": round(h_std, 3),
        "height_p95_m": round(h_p95, 3),
        "neg_pixels_clamped_pct": round(neg_clamped_pct, 3),
    }


def prepare_ndsm_cache(
    config_path: Path,
    out_dir: Path,
    user_ndsm_dir: Optional[str] = None,
    num_threads: int = 8,
    force: bool = False,
) -> Path:
    """
    Kiểm tra và cắt đủ 5.472 mảnh nDSM (.npy float32) từ 38 bình đồ vào out_dir/{train,val,test}/ndsm/.
    Giữ độc lập hoàn toàn với thư mục dsm/ để chạy Ablation Study giữa RGB+DSM và RGB+nDSM.
    """
    project_root = config_path.resolve().parent.parent
    summary_path = out_dir / "ndsm_cache_summary.json"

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
        n_train = len(list((out_dir / "train" / "ndsm").glob("*.npy"))) if (out_dir / "train" / "ndsm").exists() else 0
        n_val = len(list((out_dir / "val" / "ndsm").glob("*.npy"))) if (out_dir / "val" / "ndsm").exists() else 0
        n_test = len(list((out_dir / "test" / "ndsm").glob("*.npy"))) if (out_dir / "test" / "ndsm").exists() else 0
        if n_train == exp_train and n_val == exp_val and n_test == exp_test:
            print(
                f"[nDSM CACHE READY] Đã có sẵn đủ {exp_total} mảnh nDSM "
                f"({exp_train} Train / {exp_val} Val / {exp_test} Test) tại: {out_dir}"
            )
            return out_dir

    # Chỉ dọn sạch thư mục ndsm/ (không chạm vào images/, masks/, dsm/)
    for sp in ["train", "val", "test"]:
        target_ndsm = out_dir / sp / "ndsm"
        if target_ndsm.exists():
            shutil.rmtree(target_ndsm)
        target_ndsm.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    search_roots = resolve_ndsm_search_roots(project_root, user_ndsm_dir)

    print("=" * 80)
    print(f"CHUẨN BỊ BỘ ĐỆM {exp_total} MẢNH CHIỀU CAO VẬT THỂ nDSM (512x512 FLOAT32)")
    print("=" * 80)
    print(f"- File cấu hình split : {config_path}")
    print(
        f"- Quy mô chia tập     : {len(splits['train'])} Train ({exp_train}) / "
        f"{len(splits['val'])} Val ({exp_val}) / {len(splits['test'])} Test ({exp_test})"
    )
    print(f"- Thư mục quét nDSM   : {search_roots[0]}")
    print(f"- Thư mục đệm xuất ra : {out_dir}/{{train,val,test}}/ndsm")
    print("-" * 80)

    ndsm_summary = {
        "dataset_name": "ISPRS_Potsdam_38Tiles_nDSM_512",
        "user_ndsm_dir": str(user_ndsm_dir) if user_ndsm_dir else None,
        "patch_size": patch_size,
        "grid_offsets": grid_offsets,
        "splits": splits,
        "tiles_ndsm_detail": [],
    }

    total_patches = 0
    for split_name in ["train", "val", "test"]:
        tile_list = splits[split_name]
        print(f"\n>>> Đang cắt nDSM tập [{split_name.upper()}] ({len(tile_list)} bình đồ: {', '.join(tile_list)})...")
        for idx, tile_id in enumerate(tile_list, 1):
            t_tile = time.time()
            res = process_single_tile_ndsm(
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
            ndsm_summary["tiles_ndsm_detail"].append(res)
            print(
                f"  [{idx:02d}/{len(tile_list):02d}] Tile {tile_id} ({Path(res['ndsm_source_path']).name}) -> "
                f"{res['num_patches']} mảnh .npy | H_nDSM: [{res['height_min_m']:.2f}m .. {res['height_max_m']:.1f}m] "
                f"(Mean={res['height_mean_m']:.2f}m, P95={res['height_p95_m']:.1f}m, "
                f"Clamped<0={res['neg_pixels_clamped_pct']:.2f}%) ({dt:.1f}s)"
            )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(ndsm_summary, f, indent=2, ensure_ascii=False)

    print("=" * 80)
    print(f"HOÀN TẤT CẮT BỘ ĐỆM nDSM: {total_patches} mảnh .npy tại {out_dir} ({time.time() - t0:.1f}s)")
    print("=" * 80)
    return out_dir


def main():
    parser = argparse.ArgumentParser(
        description="Cắt sẵn 5.472 mảnh nDSM 512x512 (38 bình đồ) đồng bộ với bộ đệm RGB + Mask"
    )
    project_root = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--config",
        type=str,
        default=str(project_root / "configs" / "potsdam_38tiles_split.json"),
        help="Đường dẫn tới file potsdam_38tiles_split.json",
    )
    parser.add_argument(
        "--ndsm_dir",
        type=str,
        default=None,
        help="Thư mục chứa các file ndsm_potsdam_<RR>_<CC>.tif hoặc pred_ndsm.tif từ DSM2DTM",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(project_root / "data" / "potsdam_512"),
        help="Thư mục đệm chứa train/val/test",
    )
    parser.add_argument("--threads", type=int, default=8, help="Số luồng ghi file song song")
    parser.add_argument("--force", action="store_true", help="Cắt đè lại kể cả khi bộ đệm nDSM đã tồn tại")
    args = parser.parse_args()

    prepare_ndsm_cache(
        config_path=Path(args.config),
        out_dir=Path(args.out_dir),
        user_ndsm_dir=args.ndsm_dir,
        num_threads=args.threads,
        force=args.force,
    )


if __name__ == "__main__":
    main()
