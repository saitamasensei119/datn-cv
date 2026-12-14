"""
Tính nDSM (Normalized Digital Surface Model) từ DSM gốc và DTM dự đoán (pred_dtm.tif):
    nDSM = max(DSM - pred_dtm, 0.0)

Mặc định duyệt qua 3 thư mục trên Server:
    - /home/work2/datct/datasets/potsdam_dataset/potsdam_eval_train_dtm/dsm_potsdam_<RR>_<CC>/pred_dtm.tif
    - /home/work2/datct/datasets/potsdam_dataset/potsdam_eval_val_dtm/dsm_potsdam_<RR>_<CC>/pred_dtm.tif
    - /home/work2/datct/datasets/potsdam_dataset/potsdam_eval_test_dtm/dsm_potsdam_<RR>_<CC>/pred_dtm.tif

Kết quả lưu dưới dạng GeoTIFF float32 tại:
    /home/work2/datct/datasets/potsdam_dataset/potsdam_pred_ndsm/{train,val,test}/ndsm/dsm_potsdam_<RR>_<CC>_pred_ndsm.tif
tương thích trực tiếp với `scripts/prepare_potsdam_ndsm_cache.py --ndsm_dir ...`.
"""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio


def compute_ndsm(dsm_path: Path, dtm_path: Path, out_ndsm_path: Path) -> None:
    """Tính nDSM = max(DSM - DTM, 0) và lưu GeoTIFF float32 giữ nguyên geo-metadata."""
    with rasterio.open(dsm_path) as src_dsm:
        dsm = src_dsm.read(1).astype(np.float32)
        dsm_nodata = src_dsm.nodata
        profile = src_dsm.profile.copy()

    with rasterio.open(dtm_path) as src_dtm:
        dtm = src_dtm.read(1).astype(np.float32)
        dtm_nodata = src_dtm.nodata

    # Đồng bộ kích thước nếu pred_dtm lệch vài pixel biên so với DSM gốc
    if dtm.shape != dsm.shape:
        h = min(dsm.shape[0], dtm.shape[0])
        w = min(dsm.shape[1], dtm.shape[1])
        dsm = dsm[:h, :w]
        dtm = dtm[:h, :w]
        profile.update(height=h, width=w)

    # Mặt nạ điểm hợp lệ (loại NaN, Inf, nodata)
    valid = np.isfinite(dsm) & np.isfinite(dtm)
    if dsm_nodata is not None and np.isfinite(dsm_nodata):
        valid &= ~np.isclose(dsm, float(dsm_nodata), atol=1e-3)
    if dtm_nodata is not None and np.isfinite(dtm_nodata):
        valid &= ~np.isclose(dtm, float(dtm_nodata), atol=1e-3)

    # Tính nDSM và kẹp ngưỡng dưới vật lý >= 0.0 m
    ndsm = np.zeros_like(dsm, dtype=np.float32)
    ndsm[valid] = np.maximum(dsm[valid] - dtm[valid], 0.0)

    out_nodata = -9999.0
    if not np.all(valid):
        ndsm[~valid] = out_nodata
        profile.update(nodata=out_nodata)
    else:
        profile.update(nodata=None)

    profile.update(dtype=rasterio.float32, count=1, compress="lzw")
    out_ndsm_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_ndsm_path, "w", **profile) as dst:
        dst.write(ndsm, 1)


def find_dsm_for_tile(dsm_root: Path, split: str, tile_name: str) -> Optional[Path]:
    """Tìm file DSM gốc tương ứng với tile_name (ví dụ: dsm_potsdam_02_13)."""
    candidates = [
        dsm_root / split / "dsm" / f"{tile_name}.tif",
        dsm_root / "dsm" / f"{tile_name}.tif",
    ]
    return next((p for p in candidates if p.is_file()), None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tính nDSM từ DSM gốc và pred_dtm.tif.")
    parser.add_argument(
        "--base_dir",
        type=Path,
        default=Path("/home/work2/datct/datasets/potsdam_dataset"),
        help="Thư mục gốc chứa potsdam/rasters và potsdam_eval_*_dtm",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Thư mục đầu ra cho nDSM (mặc định: <base_dir>/potsdam_pred_ndsm)",
    )
    args = parser.parse_args()

    base_dir: Path = args.base_dir
    dsm_root = base_dir / "potsdam" / "rasters"
    out_root = args.out_dir if args.out_dir is not None else (base_dir / "potsdam_pred_ndsm")

    splits = {
        "train": base_dir / "potsdam_eval_train_dtm",
        "val": base_dir / "potsdam_eval_val_dtm",
        "test": base_dir / "potsdam_eval_test_dtm",
    }

    total_ok = 0
    for split, dtm_dir in splits.items():
        if not dtm_dir.exists():
            print(f"[SKIP] Không thấy thư mục: {dtm_dir}")
            continue

        dtm_files = sorted(dtm_dir.glob("dsm_potsdam_*/pred_dtm.tif"))
        print(f"=== {split.upper()}: {len(dtm_files)} tiles ===")

        for dtm_path in dtm_files:
            tile_name = dtm_path.parent.name
            dsm_path = find_dsm_for_tile(dsm_root, split, tile_name)
            if dsm_path is None:
                print(f"  [WARN] Không tìm thấy DSM gốc cho {tile_name}")
                continue

            out_path = out_root / split / "ndsm" / f"{tile_name}_pred_ndsm.tif"
            compute_ndsm(dsm_path, dtm_path, out_path)
            total_ok += 1
            print(f"  [OK] {out_path}")

    print(f"Hoàn tất: đã tạo {total_ok} file nDSM tại {out_root}")


if __name__ == "__main__":
    main()
