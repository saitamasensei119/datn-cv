"""
Script Bước 1: Cắt 12 bình đồ ISPRS Potsdam (6000x6000) thành 1.728 mảnh 512x512,
chuyển đổi nhãn màu RGB sang mặt nạ chỉ số lớp 1 kênh (0..5) và đóng gói file .zip
để upload lên Google Drive / Google Colab (GPU T4).
"""

import json
import os
import time
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

# Cho phép đọc ảnh bình đồ kích thước lớn (6000x6000 = 36MP)
Image.MAX_IMAGE_PIXELS = None


def rgb_to_mask_id(rgb_arr: np.ndarray) -> np.ndarray:
    """
    Chuyển đổi nhanh mảng nhãn màu RGB (H, W, 3) của ISPRS Potsdam
    sang mặt nạ chỉ số lớp 1 kênh uint8 (H, W) có giá trị từ 0 đến 5.

    Quy ước màu ISPRS Potsdam:
      0: Impervious surfaces -> (255, 255, 255) -> bit (1, 1, 1) = 7
      1: Building            -> (  0,   0, 255) -> bit (0, 0, 1) = 1
      2: Low vegetation      -> (  0, 255, 255) -> bit (0, 1, 1) = 3
      3: Tree                -> (  0, 255,   0) -> bit (0, 1, 0) = 2
      4: Car                 -> (255, 255,   0) -> bit (1, 1, 0) = 6
      5: Clutter/background  -> (255,   0,   0) -> bit (1, 0, 0) = 4
    """
    r_bit = (rgb_arr[:, :, 0] > 128).astype(np.uint8)
    g_bit = (rgb_arr[:, :, 1] > 128).astype(np.uint8)
    b_bit = (rgb_arr[:, :, 2] > 128).astype(np.uint8)
    bit_code = (r_bit << 2) | (g_bit << 1) | b_bit

    # Bảng tra cứu (LUT) cho mã 3-bit (0..7) -> class_id (0..5), mặc định 255 (ignore_index)
    lut = np.full(8, 255, dtype=np.uint8)
    lut[7] = 0  # (255, 255, 255) - Impervious surfaces
    lut[1] = 1  # (  0,   0, 255) - Building
    lut[3] = 2  # (  0, 255, 255) - Low vegetation
    lut[2] = 3  # (  0, 255,   0) - Tree
    lut[6] = 4  # (255, 255,   0) - Car
    lut[4] = 5  # (255,   0,   0) - Clutter/background
    lut[0] = 5  # (  0,   0,   0) - Phòng hờ điểm ảnh đen viền -> gán vào Clutter/background

    return lut[bit_code]


def process_single_tile(
    tile_id: str,
    split_name: str,
    raw_dir: Path,
    out_dir: Path,
    grid_offsets: list[int],
    patch_size: int = 512,
) -> dict:
    """Đọc 1 cặp bình đồ 6000x6000, cắt thành 144 mảnh 512x512 và lưu ra ổ cứng."""
    img_path = raw_dir / "Images" / f"top_potsdam_{tile_id}_RGB.tif"
    lbl_path = raw_dir / "Labels" / f"top_potsdam_{tile_id}_label.tif"

    if not img_path.exists():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {img_path}")
    if not lbl_path.exists():
        raise FileNotFoundError(f"Không tìm thấy nhãn: {lbl_path}")

    img_out_dir = out_dir / split_name / "images"
    msk_out_dir = out_dir / split_name / "masks"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    msk_out_dir.mkdir(parents=True, exist_ok=True)

    # Đọc toàn bộ bình đồ 6000x6000 vào bộ nhớ
    img_full = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    lbl_rgb_full = np.array(Image.open(lbl_path).convert("RGB"), dtype=np.uint8)

    # Chuyển đổi toàn bộ mặt nạ 6000x6000 sang chỉ số lớp 0..5 một lần (rất nhanh)
    mask_full = rgb_to_mask_id(lbl_rgb_full)

    # Thống kê số lượng điểm ảnh mỗi lớp trên bình đồ
    class_counts = np.bincount(mask_full.ravel(), minlength=6)[:6].tolist()

    tasks = []
    for row_idx, y0 in enumerate(grid_offsets):
        for col_idx, x0 in enumerate(grid_offsets):
            y1 = y0 + patch_size
            x1 = x0 + patch_size

            patch_name = f"potsdam_{tile_id}_r{row_idx:02d}_c{col_idx:02d}_y{y0:04d}_x{x0:04d}"
            img_patch = img_full[y0:y1, x0:x1, :]
            msk_patch = mask_full[y0:y1, x0:x1]

            img_save_path = img_out_dir / f"{patch_name}.jpg"
            msk_save_path = msk_out_dir / f"{patch_name}.png"
            tasks.append((img_patch, msk_patch, img_save_path, msk_save_path))

    def _save_pair(item):
        ip, mp, ipath, mpath = item
        # Lưu ảnh RGB dạng JPG chất lượng 96 (giữ nguyên độ nét không gian điểm ảnh, giảm 5x dung lượng)
        Image.fromarray(ip, mode="RGB").save(ipath, format="JPEG", quality=96, subsampling=0)
        # Lưu mặt nạ chỉ số lớp 0..5 dạng PNG 1 kênh không suy hao (lossless)
        Image.fromarray(mp, mode="L").save(mpath, format="PNG", compress_level=3)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_save_pair, tasks))

    return {
        "tile_id": tile_id,
        "split": split_name,
        "num_patches": len(tasks),
        "class_pixel_counts": class_counts,
    }


def main():
    import argparse
    import shutil

    t0 = time.time()
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Cắt bình đồ ISPRS Potsdam thành mảnh 512x512 và đóng gói .zip")
    parser.add_argument(
        "--config",
        type=str,
        default=str(project_root / "configs" / "potsdam_38tiles_split.json"),
        help="File cấu hình chia tập (mặc định: configs/potsdam_38tiles_split.json - 38 tấm 18/6/14)",
    )
    parser.add_argument(
        "--zip_name",
        type=str,
        default="potsdam_rgb_38tiles_512.zip",
        help="Tên file .zip xuất ra",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    raw_dir = project_root / "Potsdam"
    out_dir = project_root / "data" / "potsdam_512"
    zip_path = project_root / args.zip_name

    for sp in ["train", "val", "test"]:
        for sub in ["images", "masks"]:
            p_sub = out_dir / sp / sub
            if p_sub.exists():
                shutil.rmtree(p_sub)
            p_sub.mkdir(parents=True, exist_ok=True)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    grid_offsets = cfg["grid_offsets"]
    patch_size = cfg["patch_size"]
    splits = cfg["splits"]

    print("=" * 72)
    print("BƯỚC 1: CHUẨN BỊ BỘ DỮ LIỆU 12 BÌNH ĐỒ ISPRS POTSDAM (512x512) CHO COLAB")
    print("=" * 72)
    print(f"- Thư mục gốc Potsdam : {raw_dir}")
    print(f"- Thư mục xuất mảnh   : {out_dir}")
    print(f"- File nén Google Drive: {zip_path}")
    print("-" * 72)

    summary = {
        "config": cfg,
        "splits_summary": {},
        "tiles_detail": [],
    }

    total_patches = 0
    for split_name in ["train", "val", "test"]:
        tile_list = splits[split_name]
        split_patches = 0
        split_class_pixels = np.zeros(6, dtype=np.int64)

        print(f"\n>>> Đang xử lý tập [{split_name.upper()}] ({len(tile_list)} bình đồ: {', '.join(tile_list)})...")
        for idx, tile_id in enumerate(tile_list, 1):
            t_tile = time.time()
            res = process_single_tile(
                tile_id=tile_id,
                split_name=split_name,
                raw_dir=raw_dir,
                out_dir=out_dir,
                grid_offsets=grid_offsets,
                patch_size=patch_size,
            )
            dt = time.time() - t_tile
            split_patches += res["num_patches"]
            split_class_pixels += np.array(res["class_pixel_counts"], dtype=np.int64)
            summary["tiles_detail"].append(res)
            print(
                f"  [{idx}/{len(tile_list)}] Bình đồ top_potsdam_{tile_id} -> "
                f"Đã cắt {res['num_patches']} mảnh 512x512 ({dt:.1f}s)"
            )

        total_patches += split_patches
        pcts = (split_class_pixels / split_class_pixels.sum() * 100.0).round(2).tolist()
        summary["splits_summary"][split_name] = {
            "num_tiles": len(tile_list),
            "num_patches": split_patches,
            "class_pixel_counts": split_class_pixels.tolist(),
            "class_percentages": pcts,
        }
        print(
            f"  => Hoàn tất [{split_name.upper()}]: {split_patches} mảnh | "
            f"Phân bố 6 lớp (%): Imp={pcts[0]}%, Bld={pcts[1]}%, LowV={pcts[2]}%, "
            f"Tree={pcts[3]}%, Car={pcts[4]}%, Clut={pcts[5]}%"
        )

    # Lưu metadata & config vào trong thư mục data/potsdam_512 để đi kèm trong file zip
    summary_path = out_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Đóng gói thành 1 file .zip duy nhất (nén STORED vì JPG/PNG đã nén sẵn, giúp giải nén trên Colab cực nhanh)
    print("\n>>> Đang đóng gói thành file potsdam_rgb_12tiles_512.zip...")
    t_zip = time.time()
    all_files = list(out_dir.rglob("*"))
    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for file_path in all_files:
            if file_path.is_file():
                arcname = file_path.relative_to(out_dir)
                zf.write(file_path, arcname=str(arcname))
                file_count += 1

    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
    total_time = time.time() - t0
    print("=" * 72)
    print("HOÀN TẤT BƯỚC 1 THÀNH CÔNG!")
    print(f"- Tổng số mảnh 512x512 đã tạo : {total_patches} cặp (Ảnh RGB + Mặt nạ 1 kênh)")
    print(f"- Tổng số file trong gói ZIP  : {file_count} files")
    print(f"- Đường dẫn file ZIP          : {zip_path}")
    print(f"- Dung lượng file ZIP         : {zip_size_mb:.2f} MB (Đóng gói trong {time.time() - t_zip:.1f}s)")
    print(f"- Tổng thời gian thực thi     : {total_time:.1f} giây")
    print("=" * 72)


if __name__ == "__main__":
    main()

